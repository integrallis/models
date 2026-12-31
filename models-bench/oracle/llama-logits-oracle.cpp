// External oracle only: links an independently built llama.cpp, never Models (#477).
//
// For each prompt file in PROMPTS_DIR (sorted by name), tokenizes the text the way llama-server
// tokenizes a /completion prompt (add_special and parse_special both true), evaluates the prompt
// in one batch, then decodes greedily one token at a time - the path llama-server takes at
// temperature 0 / top_k 1 - for up to MAX_TOKENS tokens or an end-of-generation token. The logits
// the argmax was taken from at every step are written as an engine-neutral dump (LogitDump):
//
//   OUT_DIR/sequences.txt  prompt tokens + greedy continuation (an end-of-generation token
//                          included), one sequence per line
//   OUT_DIR/records.txt    "<sequence> <prefix length>" for every step, prompt end onward
//   OUT_DIR/logits.f32     one little-endian float32 row of n_vocab logits per record
//   OUT_DIR/oracle.json    the configuration and the llama.cpp system information
//
// `models-bench logit-dump --reference OUT_DIR` then scores the same prefixes on Models, and
// `models-bench logit-compare` reports top-1 agreement and KL for every row. Build with
// models-bench/oracle/build.sh, which records the llama.cpp revision beside the binary.
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string read_text(const fs::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

static std::string json_escape(const std::string &value) {
    std::string out;
    for (char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof buffer, "\\u%04x", c);
                    out += buffer;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

static int argmax(const float *logits, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        std::cerr << "usage: llama-logits-oracle MODEL PROMPTS_DIR OUT_DIR MAX_TOKENS THREADS CONTEXT\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const fs::path prompts_dir = argv[2];
    const fs::path out_dir = argv[3];
    const int max_tokens = std::stoi(argv[4]);
    const int threads = std::stoi(argv[5]);
    const int context = std::stoi(argv[6]);
    if (max_tokens < 1 || threads < 1 || context < 2) return 2;

    std::vector<fs::path> prompt_files;
    for (const auto &entry : fs::directory_iterator(prompts_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".txt") prompt_files.push_back(entry.path());
    }
    std::sort(prompt_files.begin(), prompt_files.end());
    if (prompt_files.empty()) {
        std::cerr << "no .txt prompts in " << prompts_dir << "\n";
        return 2;
    }

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    // LLAMA_ORACLE_NO_REPACK=1 keeps the weights memory-mapped instead of copying them into
    // llama.cpp's CPU_REPACK buffer, which needs RAM for the whole file (40.5 GB for the 45 GB
    // qwen3next artifact). Off by default; a run that sets it says so in oracle.json.
    const char *no_repack = std::getenv("LLAMA_ORACLE_NO_REPACK");
    const bool repack = !(no_repack != nullptr && std::string(no_repack) == "1");
    model_params.use_extra_bufts = repack;
    llama_model *model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) return 3;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    auto context_params = llama_context_default_params();
    context_params.n_ctx = context;
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    llama_context *ctx = llama_init_from_model(model, context_params);
    if (!ctx) return 3;

    fs::create_directories(out_dir);
    std::ofstream sequences(out_dir / "sequences.txt");
    std::ofstream records(out_dir / "records.txt");
    std::ofstream logits_out(out_dir / "logits.f32", std::ios::binary);
    if (!sequences || !records || !logits_out) return 4;
    static_assert(sizeof(float) == 4, "float32 rows");
    const uint16_t probe = 1;
    if (*reinterpret_cast<const uint8_t *>(&probe) != 1) {
        std::cerr << "big-endian hosts are not supported: logits.f32 is little-endian\n";
        return 4;
    }

    int total_records = 0;
    for (size_t sequence = 0; sequence < prompt_files.size(); ++sequence) {
        const std::string text = read_text(prompt_files[sequence]);
        int needed = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, true, true);
        std::vector<llama_token> tokens(needed);
        if (llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), needed, true, true) != needed) {
            return 5;
        }
        if (tokens.empty() || (int) tokens.size() + max_tokens > context) {
            std::cerr << prompt_files[sequence] << ": prompt of " << tokens.size()
                      << " tokens does not fit the context with " << max_tokens << " new tokens\n";
            return 5;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        const int prompt_length = (int) tokens.size();
        std::vector<llama_token> step_tokens(tokens);
        // A prompt longer than the context's n_batch cannot go in one llama_decode, so every chunk
        // but the last is decoded first; the last chunk opens the scoring loop below. A prompt of
        // at most n_batch tokens is one chunk, exactly as before this split existed.
        const int n_batch = (int) llama_n_batch(ctx);
        int consumed = 0;
        while (prompt_length - consumed > n_batch) {
            llama_batch chunk = llama_batch_get_one(step_tokens.data() + consumed, n_batch);
            if (llama_decode(ctx, chunk) != 0) {
                std::cerr << "decode failed at sequence " << sequence << " prompt chunk at " << consumed << "\n";
                return 6;
            }
            consumed += n_batch;
        }
        llama_batch batch =
            llama_batch_get_one(step_tokens.data() + consumed, (int32_t) (prompt_length - consumed));
        for (int step = 0; step < max_tokens; ++step) {
            if (llama_decode(ctx, batch) != 0) {
                std::cerr << "decode failed at sequence " << sequence << " step " << step << "\n";
                return 6;
            }
            const float *row = llama_get_logits_ith(ctx, -1);
            logits_out.write(reinterpret_cast<const char *>(row), (std::streamsize) n_vocab * sizeof(float));
            records << sequence << ' ' << (prompt_length + step) << '\n';
            ++total_records;
            const llama_token next = argmax(row, n_vocab);
            tokens.push_back(next);
            if (llama_vocab_is_eog(vocab, next)) break;
            step_tokens.assign(1, next);
            batch = llama_batch_get_one(step_tokens.data(), 1);
        }
        for (size_t i = 0; i < tokens.size(); ++i) sequences << (i ? " " : "") << tokens[i];
        sequences << '\n';
        std::cerr << prompt_files[sequence].filename().string() << ": " << prompt_length << " prompt tokens, "
                  << (tokens.size() - prompt_length) << " generated\n";
    }
    if (!logits_out.flush() || !records.flush() || !sequences.flush()) return 4;

    char description[256] = {0};
    llama_model_desc(model, description, sizeof description);
    std::ofstream meta(out_dir / "oracle.json");
    meta << "{\n"
         << "  \"engine\": \"llama.cpp\",\n"
         << "  \"model\": \"" << json_escape(model_path) << "\",\n"
         << "  \"modelDescription\": \"" << json_escape(description) << "\",\n"
         << "  \"vocabularySize\": " << n_vocab << ",\n"
         << "  \"prompts\": " << prompt_files.size() << ",\n"
         << "  \"records\": " << total_records << ",\n"
         << "  \"maxTokens\": " << max_tokens << ",\n"
         << "  \"threads\": " << threads << ",\n"
         << "  \"context\": " << context << ",\n"
         << "  \"weightRepack\": " << (repack ? "true" : "false") << ",\n"
         << "  \"tokenization\": \"llama_tokenize(add_special=true, parse_special=true)\",\n"
         << "  \"decode\": \"prompt in llama_batch_get_one chunks of at most n_batch tokens, then one token per decode, argmax\",\n"
         << "  \"systemInfo\": \"" << json_escape(llama_print_system_info()) << "\"\n"
         << "}\n";

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
