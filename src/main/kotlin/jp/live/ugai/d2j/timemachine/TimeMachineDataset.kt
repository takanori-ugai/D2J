package jp.live.ugai.d2j.timemachine

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.dataset.RandomAccessDataset
import ai.djl.training.dataset.Record
import ai.djl.util.Progress
import jp.live.ugai.d2j.seqDataIterSequential
import jp.live.ugai.d2j.timemachine.TimeMachine.loadCorpusTimeMachine

/**
 * Dataset for the Time Machine text, supporting random access and sequence partitioning.
 *
 * Prepares input and label NDArray batches for language modeling tasks. Uses a builder
 * pattern for flexible configuration.
 */
class TimeMachineDataset internal constructor(
    builder: Builder,
    private val loadCorpus: (Int) -> Pair<List<Int>, Vocab>,
) : RandomAccessDataset(builder) {
    constructor(builder: Builder) : this(builder, ::loadCorpusTimeMachine)

    /**
     * Vocabulary built from the corpus, used for tokenization and mapping.
     */
    var vocab: Vocab? = null

    private var data: NDArray // Input data NDArray for model training
    private var labels: NDArray // Label NDArray for next-token prediction
    private val numSteps: Int // Number of time steps in each sequence
    private val maxTokens: Int // Maximum number of tokens to use from the corpus
    private val batchSize: Int // Batch size for training
    private val manager: NDManager // NDManager for NDArray lifecycle management
    private var prepared: Boolean // Flag to indicate if dataset is prepared

    init {
        numSteps = builder.numSteps
        require(numSteps > 0) { "numSteps must be positive." }
        maxTokens = builder.maxTokens
        batchSize = builder.sampler.batchSize
        require(batchSize > 0) { "batchSize must be positive." }
        manager = requireNotNull(builder.manager) { "NDManager must not be null" }
        data = manager.create(Shape(0, numSteps.toLong()), DataType.INT32)
        labels = manager.create(Shape(0, numSteps.toLong()), DataType.INT32)
        prepared = false
    }

    /**
     * Returns a Record containing the input and label NDArrays for the given index.
     *
     * @param manager NDManager for array management.
     * @param index Index of the sample to retrieve.
     * @return Record containing input and label NDList.
     */
    override fun get(
        manager: NDManager,
        index: Long,
    ): Record {
        val x = data[NDIndex("{}", index)]
        val y = labels[NDIndex("{}", index)]
        return Record(NDList(x), NDList(y))
    }

    /**
     * Returns the number of available samples in the dataset.
     *
     * @return Number of samples as Long.
     */
    override fun availableSize(): Long = data.shape[0]

    /**
     * Prepares the dataset by loading the corpus, partitioning sequences, and creating NDArrays.
     * A corpus too short for a full batch and its next-token labels yields an empty dataset.
     *
     * @param progress Optional progress tracker.
     */
    @Synchronized
    override fun prepare(progress: Progress?) {
        if (prepared) return

        val (corpus, vocab) = loadCorpus(maxTokens)
        manager.newSubManager().use { scope ->
            val batches = seqDataIterSequential(corpus, batchSize, numSteps, scope)
            if (batches.isNotEmpty()) {
                val preparedData = NDArrays.concat(NDList(batches.map { it[0] }))
                val preparedLabels = NDArrays.concat(NDList(batches.map { it[1] }))
                preparedData.attach(manager)
                preparedLabels.attach(manager)
                data.close()
                labels.close()
                data = preparedData
                labels = preparedLabels
            }
        }
        this.vocab = vocab
        prepared = true
    }

    /**
     * Builder class for constructing a TimeMachineDataset with custom parameters.
     */
    class Builder : BaseBuilder<Builder>() {
        /**
         * Number of steps (sequence length) for each sample in the dataset.
         */
        var numSteps = 0

        /**
         * Maximum number of tokens to use from the corpus.
         */
        var maxTokens = 0

        /**
         * NDManager instance for managing NDArray lifecycles.
         */
        var manager: NDManager? = null

        /**
         * Returns this Builder instance for method chaining.
         */
        override fun self() = this

        /**
         * Sets the number of steps (sequence length) for the dataset.
         *
         * @param steps Number of steps per sample.
         * @return This Builder instance.
         */
        fun setSteps(steps: Int) = apply { numSteps = steps }

        /**
         * Sets the maximum number of tokens to use from the corpus.
         *
         * @param maxTokens Maximum number of tokens.
         * @return This Builder instance.
         */
        fun setMaxTokens(maxTokens: Int) = apply { this.maxTokens = maxTokens }

        /**
         * Sets the NDManager for NDArray lifecycle management.
         *
         * @param manager NDManager instance.
         * @return This Builder instance.
         */
        fun setManager(manager: NDManager) = apply { this.manager = manager }

        /**
         * Builds and returns a TimeMachineDataset instance with the configured parameters.
         *
         * @return Configured TimeMachineDataset instance.
         */
        fun build() = TimeMachineDataset(this)
    }
}
