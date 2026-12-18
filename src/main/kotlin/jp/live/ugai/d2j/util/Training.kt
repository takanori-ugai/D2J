package jp.live.ugai.d2j.util

import ai.djl.metric.Metrics
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.training.EasyTrain
import ai.djl.training.Trainer
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.dataset.Batch
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker

/**
 * Retrieves a system property as a Long value, returning a default if not set or invalid.
 */
fun getLong(
    propertyName: String,
    defaultValue: Long,
): Long = System.getProperty(propertyName)?.toLongOrNull() ?: defaultValue

/**
 * Singleton for Training.
 */
object Training {
    fun linreg(
        features: NDArray,
        w: NDArray,
        b: NDArray,
    ): NDArray = features.dot(w).add(b)

    fun squaredLoss(
        yHat: NDArray,
        y: NDArray,
    ): NDArray =
        (yHat.sub(y.reshape(yHat.shape)))
            .mul((yHat.sub(y.reshape(yHat.shape))))
            .div(2)

    fun sgd(
        params: NDList,
        lr: Float,
        batchSize: Int,
    ) = updateSgd(params, lr, batchSize, null)

    /**
     * Uses [subManager] for temporary gradient arrays during the update.
     */
    fun sgd(
        params: NDList,
        lr: Float,
        batchSize: Int,
        subManager: NDManager,
    ) = updateSgd(params, lr, batchSize, subManager)

    private fun updateSgd(
        params: NDList,
        lr: Float,
        batchSize: Int,
        subManager: NDManager?,
    ) {
        require(batchSize > 0) { "batchSize must be positive." }
        val lrt = Tracker.fixed(lr)
        val opt = Optimizer.sgd().setLearningRateTracker(lrt).build()
        for ((index, param) in params.withIndex()) {
            param.gradient.use { gradient ->
                subManager?.let { gradient.attach(it) }
                gradient.div(batchSize).use { scaledGradient ->
                    opt.update("param_$index", param, scaledGradient)
                }
            }
        }
    }

    fun accuracy(
        yHat: NDArray,
        y: NDArray,
    ): Float {
        val predictions = if (yHat.shape.dimension() > 1 && yHat.shape[1] > 1) yHat.argMax(1) else yHat
        require(predictions.size() == y.size()) {
            "Expected one label per prediction, got ${predictions.shape} and ${y.shape}."
        }
        return predictions
            .toType(DataType.INT32, false)
            .eq(y.reshape(predictions.shape).toType(DataType.INT32, false))
            .sum()
            .toType(DataType.FLOAT32, false)
            .getFloat()
    }

    fun trainingChapter6(
        trainIter: ArrayDataset,
        testIter: ArrayDataset,
        numEpochs: Int,
        trainer: Trainer,
        evaluatorMetrics: MutableMap<String, DoubleArray>,
    ): Double {
        trainer.metrics = Metrics()

        EasyTrain.fit(trainer, numEpochs, trainIter, testIter)

        val metrics = trainer.metrics

        trainer.evaluators
            .forEach { evaluator ->
                val trainMetric = metrics.getMetric("train_epoch_" + evaluator.name)
                if (trainMetric != null) {
                    evaluatorMetrics.put(
                        "train_epoch_" + evaluator.name,
                        trainMetric.map { x -> x.value }.toDoubleArray(),
                    )
                }
                val validateMetric = metrics.getMetric("validate_epoch_" + evaluator.name)
                if (validateMetric != null) {
                    evaluatorMetrics.put(
                        "validate_epoch_" + evaluator.name,
                        validateMetric.map { x -> x.value }.toDoubleArray(),
                    )
                }
            }

        return metrics.mean("epoch")
    }

    // Softmax-regression-scratch
    fun evaluateAccuracy(
        net: (NDArray) -> NDArray,
        dataIterator: Iterable<Batch>,
    ): Float {
        val metric = Accumulator(2) // numCorrectedExamples, numExamples
        for (batch in dataIterator) {
            try {
                val X = batch.data.head()
                val y = batch.labels.head()
                metric.add(floatArrayOf(accuracy(net(X), y), y.size().toFloat()))
            } finally {
                batch.close()
            }
        }
        val labelCount = metric.get(1)
        require(labelCount > 0) { "Evaluation dataset produced no labels." }
        return metric.get(0) / labelCount
    }
    // End Softmax-regression-scratch

    /**
     * MLP
     * Evaluate the loss of a model on the given dataset
     */
    fun evaluateLoss(
        net: (NDArray) -> NDArray,
        dataIterator: Iterable<Batch>,
        loss: (NDArray, NDArray) -> NDArray,
    ): Float {
        val metric = Accumulator(2) // sumLoss, numExamples

        for (batch in dataIterator) {
            try {
                val X = batch.data.head()
                val y = batch.labels.head()
                metric.add(
                    floatArrayOf(loss(net(X), y).sum().getFloat(), y.size().toFloat()),
                )
            } finally {
                batch.close()
            }
        }
        val labelCount = metric.get(1)
        require(labelCount > 0) { "Evaluation dataset produced no labels." }
        return metric.get(0) / labelCount
    }
    // End MLP
}
