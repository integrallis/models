/*
 * Copyright 2025-2026 Integrallis Software, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.integrallis.models.bench;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.integrallis.models.api.ToolSpec;
import com.integrallis.models.runtime.chat.ChatMessage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * The externally authored multi-turn request traces of the KV-routing qualification (#398).
 *
 * <p>Nothing here authors a request. MT-Bench is read from FastChat's {@code question.jsonl} and
 * the tool traces from the Berkeley Function Calling Leaderboard v3 multi-turn files, both
 * Apache-2.0 and both pinned by commit and SHA-256 in {@link #PINNED}. A file whose digest differs
 * is refused, because a trace that is not the frozen one is not the experiment.
 *
 * <p>BFCL is replayed as a request trace, not scored: its tools are declared from the pinned {@code
 * multi_turn_func_doc} files of each entry's {@code involved_classes}, one generation runs per user
 * turn, and no tool is executed. A {@code miss_func} entry withholds its {@code missed_function}
 * tools until the turn that adds them, and that turn's user message is BFCL's own {@code
 * DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC}; that is the trace's real mid-conversation tool
 * change.
 */
final class KvRoutingWorkload {

  /** FastChat commit that last changed {@code fastchat/llm_judge/data/mt_bench/question.jsonl}. */
  static final String FASTCHAT_REVISION = "b494d0c6b4e7935f1764f8439e75da3e66beccc7";

  /** The gorilla revision the repository already pins for BFCL (2026-09-12 tool study). */
  static final String BFCL_REVISION = "c15b2a151662cac9839c96d7dfb1493b5329c975";

  /**
   * BFCL {@code bfcl_eval/constants/default_prompts.py:20} at {@link #BFCL_REVISION}: the user
   * message BFCL sends on a turn that adds withheld functions.
   */
  static final String BFCL_ADDED_FUNCTIONS_PROMPT =
      "I have updated some more functions you can choose from. What about now?";

  /**
   * BFCL {@code bfcl_eval/constants/category_mapping.py:130} at {@link #BFCL_REVISION}: the
   * function-document file of each multi-turn class.
   */
  static final Map<String, String> BFCL_CLASS_DOCS =
      Map.of(
          "GorillaFileSystem", "gorilla_file_system.json",
          "MathAPI", "math_api.json",
          "MessageAPI", "message_api.json",
          "TwitterAPI", "posting_api.json",
          "TicketAPI", "ticket_api.json",
          "TradingBot", "trading_bot.json",
          "TravelAPI", "travel_booking.json",
          "VehicleControlAPI", "vehicle_control.json");

  /** Relative path inside the workload directory to its pinned SHA-256. */
  static final Map<String, String> PINNED;

  static {
    Map<String, String> pinned = new LinkedHashMap<>();
    pinned.put(
        "mt_bench/question.jsonl",
        "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7");
    pinned.put(
        "bfcl/BFCL_v3_multi_turn_base.json",
        "edaea7666e0089062c30f3ac511914d5c27414dbe9b8214488191980d873b145");
    pinned.put(
        "bfcl/BFCL_v3_multi_turn_miss_func.json",
        "e6cfbd225ac1182c82bfcd0a83410babd410a8cf2050942894017829e9a57e23");
    pinned.put(
        "bfcl/multi_turn_func_doc/gorilla_file_system.json",
        "26c01bed25bf7affbc8d281cc8124ccdc220a64c374ac4a7a9181dea0a0468ee");
    pinned.put(
        "bfcl/multi_turn_func_doc/math_api.json",
        "83fa31708c89442bdcf12ac4dfbe3be8663ec9183a1b1524a9fda98164bc7e0b");
    pinned.put(
        "bfcl/multi_turn_func_doc/message_api.json",
        "2855068a0e77c4f1861fb2c1aa581590af85eb4b56994c6ebf79e30afb83be24");
    pinned.put(
        "bfcl/multi_turn_func_doc/posting_api.json",
        "87f9fc404a06e4107d7c366f1399c596440e84c16cb119faf374b2f532d86e8b");
    pinned.put(
        "bfcl/multi_turn_func_doc/ticket_api.json",
        "1d78a0bbc15ca2dca3a2228be690b8b929783b2715175cd05b80ee2106581897");
    pinned.put(
        "bfcl/multi_turn_func_doc/trading_bot.json",
        "c04b85e9ea0795a0fea1e1c3608795aa720edde52539b2e71897aa207976a25f");
    pinned.put(
        "bfcl/multi_turn_func_doc/travel_booking.json",
        "5247c1f4db044d4c18c30cc8e3a4e2a0c818aa122f4aae62f9b95d94dec065a3");
    pinned.put(
        "bfcl/multi_turn_func_doc/vehicle_control.json",
        "a0366b59ad6eabb10410eadf95aa5991262ad0bbc3f560ebba45d7fc3e4f2808");
    PINNED = Map.copyOf(pinned);
  }

  private static final ObjectMapper JSON = new ObjectMapper();

  private KvRoutingWorkload() {}

  /** The trace sources the protocol names. */
  enum Source {
    MT_BENCH("mt-bench", "mt_bench/question.jsonl"),
    BFCL_MULTI_TURN_BASE("bfcl-multi-turn-base", "bfcl/BFCL_v3_multi_turn_base.json"),
    BFCL_MULTI_TURN_MISS_FUNC(
        "bfcl-multi-turn-miss-func", "bfcl/BFCL_v3_multi_turn_miss_func.json");

    private final String id;
    private final String file;

    Source(String id, String file) {
      this.id = id;
      this.file = file;
    }

    String id() {
      return id;
    }

    String file() {
      return file;
    }

    boolean tools() {
      return this != MT_BENCH;
    }

    static Source parse(String value) {
      for (Source source : values()) {
        if (source.id.equals(value == null ? "" : value.trim().toLowerCase(Locale.ROOT))) {
          return source;
        }
      }
      throw new IllegalArgumentException(
          "--workload must be one of mt-bench, bfcl-multi-turn-base, bfcl-multi-turn-miss-func: "
              + value);
    }
  }

  /** One user turn: its task, its input and the tools declared while it runs. */
  record Request(String taskType, ChatMessage input, List<ToolSpec> tools, boolean toolsChanged) {
    Request {
      tools = List.copyOf(tools);
    }
  }

  /** One conversation of the trace, in the source's own order. */
  record Conversation(String id, List<Request> requests) {
    Conversation {
      requests = List.copyOf(requests);
    }
  }

  /** A loaded trace and the digests of the files it was read from. */
  record Trace(Source source, List<Conversation> conversations, Map<String, String> files) {
    Trace {
      conversations = List.copyOf(conversations);
      files = Map.copyOf(files);
    }
  }

  /**
   * Loads the first {@code limit} conversations of a pinned source, refusing any file whose digest
   * differs from {@link #PINNED}.
   */
  static Trace load(Source source, Path directory, int limit) throws IOException {
    return load(source, directory, limit, true);
  }

  /**
   * Loads a trace; {@code verify=false} is for tests that read a small file in the same format and
   * never for a measurement.
   */
  static Trace load(Source source, Path directory, int limit, boolean verify) throws IOException {
    Map<String, String> digests = new LinkedHashMap<>();
    Path file = verified(directory, source.file(), verify, digests);
    List<Conversation> conversations =
        switch (source) {
          case MT_BENCH -> mtBench(file, limit);
          case BFCL_MULTI_TURN_BASE, BFCL_MULTI_TURN_MISS_FUNC ->
              bfcl(file, directory, limit, verify, digests);
        };
    return new Trace(source, conversations, digests);
  }

  private static List<Conversation> mtBench(Path file, int limit) throws IOException {
    List<Conversation> conversations = new ArrayList<>();
    for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      if (conversations.size() == limit) {
        break;
      }
      JsonNode row = JSON.readTree(line);
      List<Request> requests = new ArrayList<>();
      for (JsonNode turn : required(row, "turns")) {
        requests.add(new Request("chat", ChatMessage.user(turn.asText()), List.of(), false));
      }
      conversations.add(
          new Conversation("mt-bench-" + required(row, "question_id").asText(), requests));
    }
    return conversations;
  }

  private static List<Conversation> bfcl(
      Path file, Path directory, int limit, boolean verify, Map<String, String> digests)
      throws IOException {
    Map<String, List<ToolSpec>> docs = new LinkedHashMap<>();
    List<Conversation> conversations = new ArrayList<>();
    for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      if (conversations.size() == limit) {
        break;
      }
      JsonNode row = JSON.readTree(line);
      List<ToolSpec> all = new ArrayList<>();
      for (JsonNode involved : required(row, "involved_classes")) {
        String docFile = BFCL_CLASS_DOCS.get(involved.asText());
        if (docFile == null) {
          throw new IOException("unknown BFCL class " + involved.asText());
        }
        if (!docs.containsKey(docFile)) {
          docs.put(
              docFile,
              functionDocs(
                  verified(directory, "bfcl/multi_turn_func_doc/" + docFile, verify, digests)));
        }
        all.addAll(docs.get(docFile));
      }
      Map<Integer, Set<String>> withheld = new LinkedHashMap<>();
      Set<String> hidden = new LinkedHashSet<>();
      JsonNode missed = row.path("missed_function");
      for (Map.Entry<String, JsonNode> entry : missed.properties()) {
        Set<String> names = new LinkedHashSet<>();
        entry.getValue().forEach(name -> names.add(name.asText()));
        withheld.put(Integer.parseInt(entry.getKey()), names);
        hidden.addAll(names);
      }
      List<Request> requests = new ArrayList<>();
      JsonNode turns = required(row, "question");
      for (int index = 0; index < turns.size(); index++) {
        JsonNode messages = turns.get(index);
        boolean changed = withheld.containsKey(index);
        if (changed) {
          hidden.removeAll(withheld.get(index));
        }
        List<ToolSpec> declared =
            all.stream().filter(tool -> !hidden.contains(tool.name())).toList();
        String text;
        if (messages.isEmpty()) {
          if (!changed) {
            throw new IOException(row.path("id").asText() + " turn " + index + " has no message");
          }
          text = BFCL_ADDED_FUNCTIONS_PROMPT;
        } else if (messages.size() == 1 && "user".equals(messages.get(0).path("role").asText())) {
          text = messages.get(0).path("content").asText();
        } else {
          throw new IOException(
              row.path("id").asText() + " turn " + index + " is not one user message");
        }
        requests.add(new Request("tool-use", ChatMessage.user(text), declared, changed));
      }
      conversations.add(new Conversation(required(row, "id").asText(), requests));
    }
    return conversations;
  }

  private static List<ToolSpec> functionDocs(Path file) throws IOException {
    List<ToolSpec> tools = new ArrayList<>();
    for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
      if (line.isBlank()) {
        continue;
      }
      JsonNode doc = JSON.readTree(line);
      tools.add(
          new ToolSpec(
              required(doc, "name").asText(),
              required(doc, "description").asText(),
              JSON.writeValueAsString(required(doc, "parameters"))));
    }
    return tools;
  }

  private static Path verified(
      Path directory, String relative, boolean verify, Map<String, String> digests)
      throws IOException {
    Path file = directory.resolve(relative);
    if (!Files.isRegularFile(file)) {
      throw new IOException(
          "workload file missing: "
              + file
              + " (fetch it with the experiment's fetch-workloads.sh)");
    }
    String actual = Hashing.sha256(file);
    if (verify && !actual.equals(PINNED.get(relative))) {
      throw new IOException(
          "workload file "
              + relative
              + " has SHA-256 "
              + actual
              + ", not the pinned "
              + PINNED.get(relative));
    }
    digests.put(relative, actual);
    return file;
  }

  private static JsonNode required(JsonNode node, String field) throws IOException {
    JsonNode value = node.get(field);
    if (value == null || value.isNull()) {
      throw new IOException("workload row lacks " + field + ": " + node);
    }
    return value;
  }
}
