import com.integrallis.models.backend.purejava.SafetensorsRerankingModel;
import java.nio.file.Path;
import java.util.List;

/**
 * Prints the raw bits of the one-logit DeBERTa reranker's scores on the mxbai reference set (#355).
 *
 * <p>Run it against a backend-java jar built before the N-label head and one built after: the two
 * outputs must be byte-identical. Usage: {@code java -cp <backend-java classpath> RerankerBits.java
 * <mxbai-rerank-xsmall-v1 directory>}.
 */
public class RerankerBits {
  public static void main(String[] args) {
    // The documents and query of MxbaiDebertaRerankerIntegrationTest.
    var documents =
        List.of(
            "Berlin has a population of about 3.7 million people.",
            "The Eiffel Tower is located in Paris.",
            "Berlin is well known for its museums and its metropolitan area of about six million"
                + " people.",
            "Domestic cats sleep for a large part of the day.",
            "New York City had an estimated population of 8,804,190 in 2020.",
            "The Berlin Wall divided the city from 1961 until 1989.");
    try (var model = SafetensorsRerankingModel.load(Path.of(args[0]))) {
      List<Double> scores = model.scoreAll("What is the population of Berlin?", documents);
      for (int index = 0; index < scores.size(); index++) {
        double score = scores.get(index);
        System.out.println(
            index + " " + Long.toHexString(Double.doubleToRawLongBits(score)) + " " + score);
      }
    }
  }
}
