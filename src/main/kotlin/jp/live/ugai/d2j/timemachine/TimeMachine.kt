package jp.live.ugai.d2j.timemachine

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.Trainer
import ai.djl.training.dataset.RandomAccessDataset
import ai.djl.training.loss.Loss
import ai.djl.training.loss.SoftmaxCrossEntropyLoss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.d2j.flattenParametersIfAvailable
import jp.live.ugai.d2j.util.Accumulator
import jp.live.ugai.d2j.util.StopWatch
import jp.live.ugai.d2j.util.Training.sgd
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.URI

/**
 * Singleton for TimeMachine.
 */
object TimeMachine {
    private const val DOWNLOAD_TIMEOUT_MILLIS = 15_000

    /**
     * Splits text lines into tokens based on the specified tokenization strategy.
     *
     * @param lines The input text lines to tokenize.
     * @param token The tokenization mode: "word" for whitespace splitting, "char" for character splitting.
     * @return A list of token lists, one per input line.
     */
    fun tokenize(
        lines: List<String>,
        token: String,
    ): List<List<String>> =
        when (token) {
            "word" -> lines.map { it.split(" ".toRegex()).filter { word -> word.isNotEmpty() } }
            "char" -> lines.map { it.split("".toRegex()).filter { char -> char.isNotEmpty() } }
            else -> throw IllegalArgumentException("ERROR: unknown token type: $token")
        }

    /**
     * Reads the Time Machine dataset lines from the remote source.
     *
     * @return The raw text lines from the dataset.
     */
    fun readTimeMachine(): List<String> {
        val connection = URI("https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt").toURL().openConnection()
        connection.connectTimeout = DOWNLOAD_TIMEOUT_MILLIS
        connection.readTimeout = DOWNLOAD_TIMEOUT_MILLIS
        return BufferedReader(InputStreamReader(connection.getInputStream(), Charsets.UTF_8)).use { inp ->
            inp.readLines().map { line ->
                line.replace("[^A-Za-z]+".toRegex(), " ").trim().lowercase(java.util.Locale.getDefault())
            }
        }
    }

    /**
     * Loads and tokenizes the Time Machine corpus, returning token ids and vocabulary.
     *
     * @param maxTokens The maximum number of tokens to keep (0 or less for no limit).
     * @return A pair of token id list and vocabulary.
     */
    fun loadCorpusTimeMachine(maxTokens: Int): Pair<List<Int>, Vocab> {
        val lines = readTimeMachine()
        val tokens = tokenize(lines, "char")
        val vocab = Vocab(tokens, 0, listOf<String>())
        // Since each text line in the time machine dataset is not necessarily a
        // sentence or a paragraph, flatten all the text lines into a single list
        var corpus =
            tokens.flatMap { token ->
                token.filter { it.isNotEmpty() }.map { vocab.getIdx(it) }
            }
        if (maxTokens > 0 && corpus.size > maxTokens) {
            corpus = corpus.subList(0, maxTokens)
        }
        return Pair(corpus, vocab)
    }

    /**
     * Generates text by predicting the next tokens from a prefix.
     *
     * @param prefix The seed text to start generation.
     * @param numPreds The number of tokens to generate.
     * @param net The model (scratch or concise) used for prediction.
     * @param vocab The vocabulary for token conversions.
     * @param device The device to run inference on.
     * @param manager The NDManager used for array creation.
     * @return The generated text.
     */
    fun predictCh8(
        prefix: String,
        numPreds: Int,
        net: Any,
        vocab: Vocab,
        device: Device,
        manager: NDManager,
    ): String {
        require(prefix.isNotEmpty()) { "Text generation requires a nonempty prefix." }
        return manager.newSubManager(device).use { predictionManager ->
            val outputs = mutableListOf(vocab.getIdx(prefix.first().toString()))
            val getInput = {
                predictionManager.create(intArrayOf(outputs.last()), Shape(1, 1))
            }
            when (net) {
                is RNNModelScratch -> {
                    var state: NDList = net.beginState(1, device).also { it.attach(predictionManager) }
                    for (c in prefix.substring(1)) { // Warm-up period
                        state = net.forward(getInput(), state).second
                        outputs.add(vocab.getIdx("" + c))
                    }
                    repeat(numPreds) {
                        val pair = net.forward(getInput(), state)
                        val y = pair.first
                        state = pair.second
                        outputs.add(
                            y
                                .argMax(1)
                                .reshape(Shape(1))
                                .getLong(0L)
                                .toInt(),
                        )
                    }
                }

                is AbstractBlock -> {
                    val store = ParameterStore(predictionManager, false)
                    var state: NDList? = null

                    fun forwardStep(): NDList {
                        val inputs = NDList(getInput())
                        state?.let { inputs.addAll(it) }
                        val result = net.forward(store, inputs, false)
                        state = result.subNDList(1)
                        return result
                    }

                    for (c in prefix.drop(1)) {
                        forwardStep()
                        outputs.add(vocab.getIdx(c.toString()))
                    }
                    repeat(numPreds) {
                        outputs.add(
                            forwardStep()
                                .head()
                                .argMax(1)
                                .getLong(0L)
                                .toInt(),
                        )
                    }
                }

                else -> {
                    throw IllegalArgumentException("Unsupported network type: ${net::class.simpleName}")
                }
            }

            outputs.joinToString("") { vocab.idxToToken[it] }
        }
    }

    /**
     * Trains a language model for a number of epochs and prints periodic metrics.
     *
     * @param net The model to train.
     * @param dataset The training dataset.
     * @param vocab The vocabulary for decoding predictions.
     * @param lr The learning rate.
     * @param numEpochs The number of training epochs.
     * @param device The device to train on.
     * @param useRandomIter Reset the recurrent state for every batch when true. Use false
     *   only when each row in a batch continues the corresponding row in the preceding
     *   batch of the same size. The dataset sampler determines the batch order.
     * @param manager The NDManager for array allocation.
     */
    fun trainCh8(
        net: Any,
        dataset: RandomAccessDataset,
        vocab: Vocab,
        lr: Int,
        numEpochs: Int,
        device: Device,
        useRandomIter: Boolean,
        manager: NDManager,
    ) {
        val loss = SoftmaxCrossEntropyLoss()

        fun trainEpochs(
            updater: (Int, NDManager) -> Unit,
            trainer: Trainer? = null,
        ) {
            var perplexity = 0.0
            var speed = 0.0
            for (epoch in 1..numEpochs) {
                val result = trainEpoch(net, dataset, loss, updater, device, useRandomIter, manager, trainer)
                perplexity = result.first
                speed = result.second
                if (epoch % 10 == 0) {
                    println("$epoch : $perplexity")
                }
            }
            println("perplexity: %.1f, %.1f tokens/sec on %s%n".format(perplexity, speed, device))
        }

        when (net) {
            is RNNModelScratch -> {
                trainEpochs({ batchSize, scope -> sgd(net.params, lr.toFloat(), batchSize, scope) })
            }

            is AbstractBlock -> {
                // Keep parameters in the caller's manager so the trained block outlives the trainer.
                manager.newSubManager().use { initManager ->
                    val iterator = dataset.getData(initManager).iterator()
                    if (iterator.hasNext()) {
                        iterator.next().use { sample ->
                            net.initialize(manager, DataType.FLOAT32, sample.data.head().shape)
                            flattenParametersIfAvailable(net)
                        }
                    }
                }

                val optimizer = Optimizer.sgd().setLearningRateTracker(Tracker.fixed(lr.toFloat())).build()
                val config = DefaultTrainingConfig(loss).optOptimizer(optimizer).optDevices(arrayOf(device))
                Model.newInstance("time-machine", device, manager.engine.engineName).use { model ->
                    model.block = net
                    model.newTrainer(config).use { trainer ->
                        trainEpochs({ _, _ -> trainer.step() }, trainer)
                    }
                }
            }

            else -> {
                throw IllegalArgumentException("Unsupported network type: ${net::class.simpleName}")
            }
        }

        println(predictCh8("time traveller", 50, net, vocab, device, manager))
        println(predictCh8("traveller", 50, net, vocab, device, manager))
    }

    /**
     * Trains the model for a single epoch and returns perplexity and speed.
     *
     * @param net The model to train.
     * @param dataset The training dataset.
     * @param loss The loss function.
     * @param updater Parameter update function.
     * @param device The device to train on.
     * @param useRandomIter Reset the recurrent state for every batch when true. Use false
     *   only when each row in a batch continues the corresponding row in the preceding
     *   batch of the same size. The dataset sampler determines the batch order.
     * @param manager The NDManager for array allocation.
     * @return A pair of (perplexity, tokens per second).
     */
    fun trainEpochCh8(
        net: Any,
        dataset: RandomAccessDataset,
        loss: Loss,
        updater: (Int, NDManager) -> Unit,
        device: Device,
        useRandomIter: Boolean,
        manager: NDManager,
    ): Pair<Double, Double> = trainEpoch(net, dataset, loss, updater, device, useRandomIter, manager, null)

    private fun trainEpoch(
        net: Any,
        dataset: RandomAccessDataset,
        loss: Loss,
        updater: (Int, NDManager) -> Unit,
        device: Device,
        useRandomIter: Boolean,
        manager: NDManager,
        trainer: Trainer?,
    ): Pair<Double, Double> {
        val watch = StopWatch()
        val metric = Accumulator(2) // Sum of training loss, no. of tokens
        manager.newSubManager().use { epochManager ->
            var state: NDList? = null
            var previousBatchSize = 0
            for (batch in dataset.getData(epochManager)) {
                batch.use {
                    epochManager.newSubManager().use { stepManager ->
                        val x =
                            batch.data
                                .head()
                                .toDevice(device, true)
                                .also { it.attach(stepManager) }
                        val labels =
                            batch.labels
                                .head()
                                .toDevice(device, true)
                                .also { it.attach(stepManager) }
                        val y = labels.transpose().reshape(-1)
                        val batchSize = x.shape[0].toInt()

                        val carryState =
                            if (!useRandomIter && previousBatchSize == batchSize) state else null
                        val collector = trainer?.newGradientCollector() ?: manager.engine.newGradientCollector()
                        collector.use { gc ->
                            val (logits, nextState) =
                                if (net is RNNModelScratch) {
                                    net.forward(x, carryState ?: net.beginState(batchSize, device).also { it.attach(stepManager) })
                                } else {
                                    val inputs = NDList(x)
                                    carryState?.let { inputs.addAll(it) }
                                    val result =
                                        trainer?.forward(inputs)
                                            ?: (net as AbstractBlock).forward(ParameterStore(stepManager, false), inputs, true)
                                    result.head() to result.subNDList(1)
                                }
                            val batchLoss = loss.evaluate(NDList(y), NDList(logits)).mean()
                            gc.backward(batchLoss)
                            metric.add(floatArrayOf(batchLoss.getFloat() * y.size(), y.size().toFloat()))
                            val detached = NDList(nextState.map { it.stopGradient() })
                            detached.attach(epochManager)
                            state?.close()
                            state = detached
                        }
                        gradClipping(net, 1, stepManager)
                        updater(1, stepManager) // The loss is already averaged.
                        previousBatchSize = batchSize
                    }
                }
            }
        }
        val tokenCount = metric.get(1)
        require(tokenCount > 0) { "Training dataset produced no tokens for this epoch." }
        return Pair(Math.exp((metric.get(0) / tokenCount).toDouble()), tokenCount / watch.stop())
    }

    /**
     * Clips gradients to mitigate exploding gradients.
     *
     * @param net The model whose gradients will be clipped.
     * @param theta The clipping threshold.
     * @param manager The NDManager for gradient operations.
     */
    fun gradClipping(
        net: Any,
        theta: Int,
        manager: NDManager?,
    ) {
        val params: NDList =
            when (net) {
                is RNNModelScratch -> net.params
                is AbstractBlock -> NDList().apply { net.parameters.forEach { add(it.value.array) } }
                else -> throw IllegalArgumentException("Unsupported network type: ${net::class.simpleName}")
            }
        val norm =
            Math.sqrt(
                params.sumOf { p ->
                    val gradient = p.gradient.stopGradient()
                    gradient.attach(manager)
                    gradient
                        .pow(2)
                        .sum()
                        .getFloat()
                        .toDouble()
                },
            )
        if (norm > theta) {
            for (param in params) {
                val gradient = param.gradient
                gradient.muli(theta / norm)
            }
        }
    }
}
