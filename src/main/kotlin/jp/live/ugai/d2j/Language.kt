package jp.live.ugai.d2j

import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.d2j.timemachine.TimeMachine.readTimeMachine
import jp.live.ugai.d2j.timemachine.TimeMachine.tokenize
import jp.live.ugai.d2j.timemachine.Vocab
import kotlin.random.Random

/**
 * Displays n-gram frequencies and demonstrates random and sequential sequence sampling.
 */
fun main() =
    NDManager.newBaseManager().use { manager ->
        // A line break in the corpus does not necessarily mark a sentence boundary.
        val corpus = tokenize(readTimeMachine(), "word").flatten()
        for (order in 1..3) {
            val ngrams = corpus.windowed(order) { it.joinToString(" ") }
            val frequencies = Vocab(listOf(ngrams), -1, emptyList()).tokenFreqs
            println("${frequencies.size} distinct $order-grams")
            for ((token, count) in frequencies.take(10)) {
                println("$token: $count")
            }
        }

        val example = List(35) { it }
        println("Random batches")
        for (batch in seqDataIterRandom(example, 2, 5, manager)) {
            println("X: ${batch[0]}")
            println("Y: ${batch[1]}")
        }

        println("Sequential batches")
        for (batch in seqDataIterSequential(example, 2, 5, manager)) {
            println("X: ${batch[0]}")
            println("Y: ${batch[1]}")
        }
    }

/**
 * Generates complete minibatches of shuffled subsequences.
 */
fun seqDataIterRandom(
    corpusInput: List<Int>,
    batchSize: Int,
    numSteps: Int,
    manager: NDManager,
): List<NDList> = seqDataIterRandom(corpusInput, batchSize, numSteps, manager, Random.Default)

internal fun seqDataIterRandom(
    corpusInput: List<Int>,
    batchSize: Int,
    numSteps: Int,
    manager: NDManager,
    random: Random,
): List<NDList> {
    val offset = sampleOffset(corpusInput.size, batchSize, numSteps, random) ?: return emptyList()
    val starts = (offset..(corpusInput.lastIndex - numSteps) step numSteps).shuffled(random)
    return starts.chunked(batchSize).takeWhile { it.size == batchSize }.map { startsInBatch ->
        sequenceBatch(corpusInput, startsInBatch, numSteps, manager)
    }
}

/**
 * Returns a sequence of length [numSteps] starting from [pos].
 */
fun data(
    pos: Int,
    corpus: List<Int>,
    numSteps: Int,
): List<Int> = corpus.subList(pos, pos + numSteps)

/**
 * Generates complete minibatches whose rows continue in the next batch.
 */
fun seqDataIterSequential(
    corpus: List<Int>,
    batchSize: Int,
    numSteps: Int,
    manager: NDManager,
): List<NDList> {
    val offset = sampleOffset(corpus.size, batchSize, numSteps, Random.Default) ?: return emptyList()
    val streamLength = (corpus.lastIndex - offset) / batchSize
    return List(streamLength / numSteps) { batch ->
        val starts = List(batchSize) { row -> offset + row * streamLength + batch * numSteps }
        sequenceBatch(corpus, starts, numSteps, manager)
    }
}

private fun sampleOffset(
    corpusSize: Int,
    batchSize: Int,
    numSteps: Int,
    random: Random,
): Int? {
    require(batchSize > 0) { "batchSize must be positive." }
    require(numSteps > 0) { "numSteps must be positive." }

    // Leave room for one full batch and its next-token labels.
    val spareTokens = corpusSize - 1L - batchSize.toLong() * numSteps
    if (spareTokens < 0) {
        return null
    }
    return random.nextInt(minOf(spareTokens, numSteps - 1L).toInt() + 1)
}

private fun sequenceBatch(
    corpus: List<Int>,
    starts: List<Int>,
    numSteps: Int,
    manager: NDManager,
): NDList {
    val shape = Shape(starts.size.toLong(), numSteps.toLong())
    val inputs = IntArray(starts.size * numSteps)
    val labels = IntArray(inputs.size)
    for ((row, start) in starts.withIndex()) {
        for (step in 0 until numSteps) {
            val index = row * numSteps + step
            inputs[index] = corpus[start + step]
            labels[index] = corpus[start + step + 1]
        }
    }
    return NDList(manager.create(inputs, shape), manager.create(labels, shape))
}

class Language
