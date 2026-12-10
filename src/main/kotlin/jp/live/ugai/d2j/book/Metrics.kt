package jp.live.ugai.d2j.book

import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.pow

/** Consecutive complete block means. An incomplete final block is dropped. */
fun smooth(
    losses: List<Double>,
    window: Int = 25,
): List<Double> {
    require(window > 0)
    return losses.windowed(window, window) { it.average() }
}

/** The first completed block whose mean reaches [target]. */
fun stepsToReach(
    losses: List<Double>,
    target: Double,
    window: Int = 25,
): Int? {
    val block = smooth(losses, window).indexOfFirst { it <= target }
    return if (block == -1) null else (block + 1) * window
}

/** The sum over the final window divided by its configured size, as in D2L. */
fun finalLoss(
    losses: List<Double>,
    window: Int = 100,
): Double {
    require(window > 0)
    val value = losses.takeLast(window).sum() / window
    return if (value.isFinite()) value else Double.POSITIVE_INFINITY
}

/** Linear warmup followed by a half cosine, clipped to zero at the end. */
fun cosineWarmup(
    step: Int,
    steps: Int,
    warmup: Int,
): Double {
    require(step >= 0 && steps > 0 && warmup in 0 until steps)
    if (step < warmup) return step.toDouble() / warmup
    val progress = min(1.0, (step - warmup).toDouble() / (steps - warmup))
    return (1.0 + cos(Math.PI * progress)) / 2.0
}

private fun <T> ngrams(
    tokens: List<T>,
    order: Int,
): Map<List<T>, Int> = tokens.windowed(order).groupingBy { it }.eachCount()

/** Character n-gram F-score. Spaces are excluded and Unicode code points are counted as characters. */
fun chrf(
    prediction: String,
    reference: String,
    order: Int = 6,
    beta: Double = 2.0,
): Double {
    require(order > 0 && beta > 0 && beta.isFinite())
    val predicted =
        prediction
            .replace(" ", "")
            .codePoints()
            .toArray()
            .asList()
    val expected =
        reference
            .replace(" ", "")
            .codePoints()
            .toArray()
            .asList()
    var precision = 0.0
    var recall = 0.0
    for (n in 1..minOf(order, predicted.size, expected.size)) {
        val counts = ngrams(predicted, n)
        val referenceCounts = ngrams(expected, n)
        val overlap = counts.entries.sumOf { (gram, count) -> min(count, referenceCounts[gram] ?: 0) }
        precision += overlap.toDouble() / (predicted.size - n + 1)
        recall += overlap.toDouble() / (expected.size - n + 1)
    }
    if (precision + recall == 0.0) return 0.0
    val weight = beta * beta
    return (1 + weight) * precision * recall / (order * (weight * precision + recall))
}

/** BLEU with clipped word n-gram counts and the same weights as the D2L implementation. */
fun bleu(
    prediction: String,
    reference: String,
    order: Int,
): Double {
    require(order >= 0)
    val predicted = prediction.split(' ')
    val expected = reference.split(' ')
    var score = exp(min(0.0, 1 - expected.size.toDouble() / predicted.size))
    for (n in 1..min(order, predicted.size)) {
        val counts = ngrams(predicted, n)
        val referenceCounts = ngrams(expected, n)
        val correct = counts.entries.sumOf { (gram, count) -> min(count, referenceCounts[gram] ?: 0) }
        score *= (correct.toDouble() / (predicted.size - n + 1)).pow(0.5.pow(n))
    }
    return score
}
