package jp.live.ugai.d2j

import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import jp.live.ugai.d2j.timemachine.TimeMachine.loadCorpusTimeMachine
import jp.live.ugai.d2j.timemachine.Vocab

/**
 * Represents SeqDataLoader.
 */
class SeqDataLoader(
    batchSize: Int,
    numSteps: Int,
    useRandomIter: Boolean,
    maxTokens: Int,
) : Iterable<NDList> {
    /**
     * The dataIter.
     */
    var dataIter: List<NDList>

    /**
     * The corpus.
     */
    var corpus: List<Int>

    /**
     * The vocab.
     */
    var vocab: Vocab

    /**
     * The batchSize.
     */
    var batchSize: Int

    /**
     * The numSteps.
     */
    var numSteps: Int

    init {
        /**
         * The manager.
         */
        val manager = NDManager.newBaseManager()

        /**
         * The corpusVocabPair.
         */
        val corpusVocabPair = loadCorpusTimeMachine(maxTokens)
        corpus = corpusVocabPair.first
        vocab = corpusVocabPair.second
        this.batchSize = batchSize
        this.numSteps = numSteps
        if (useRandomIter) {
            dataIter = seqDataIterRandom(corpus, batchSize, numSteps, manager)
        } else {
            dataIter = seqDataIterSequential(corpus, batchSize, numSteps, manager)
        }
    }

    /**
     * Executes iterator.
     */
    override fun iterator(): Iterator<NDList> = dataIter.iterator()

    /**
     * Generate a minibatch of subsequences using random sampling.
     */
    fun seqDataIterRandom(
        corpus: List<Int>,
        batchSize: Int,
        numSteps: Int,
        manager: NDManager,
    ): List<NDList> =
        jp.live.ugai.d2j
            .seqDataIterRandom(corpus, batchSize, numSteps, manager)

    /**
     * Generate a minibatch of subsequences using sequential partitioning.
     */
    fun seqDataIterSequential(
        corpus: List<Int>,
        batchSize: Int,
        numSteps: Int,
        manager: NDManager,
    ): List<NDList> =
        jp.live.ugai.d2j
            .seqDataIterSequential(corpus, batchSize, numSteps, manager)

    companion object {
        /**
         * Return the iterator and the vocabulary of the time machine dataset.
         */
        fun loadDataTimeMachine(
            batchSize: Int,
            numSteps: Int,
            useRandomIter: Boolean,
            maxTokens: Int,
        ): Pair<List<NDList>, Vocab> {
            val seqData = SeqDataLoader(batchSize, numSteps, useRandomIter, maxTokens)
            return Pair(seqData.dataIter, seqData.vocab) // ArrayList<NDList>, Vocab
        }
    }
}
