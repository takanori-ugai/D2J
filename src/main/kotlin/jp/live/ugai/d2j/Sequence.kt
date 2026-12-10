package jp.live.ugai.d2j

import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.SequentialBlock
import ai.djl.nn.core.Linear
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.EasyTrain
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.initializer.XavierInitializer
import ai.djl.training.listener.TrainingListener
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.translate.NoopTranslator
import kotlin.math.sqrt

/**
 * Generates synthetic time-series data and trains a sequence prediction model.
 */
fun main() {
    System.setProperty("org.slf4j.simpleLogger.showThreadName", "false")
    System.setProperty("org.slf4j.simpleLogger.showLogName", "true")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.pytorch", "WARN")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.mxnet", "ERROR")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.ndarray.index", "ERROR")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.tensorflow", "WARN")

    NDManager.newBaseManager().use { manager ->
        val totalPoints = 1000L
        val tau = 4L
        val nTrain = 600L

        val time = manager.arange(1f, (totalPoints + 1).toFloat())
        val noise = manager.randomNormal(0f, 0.2f, Shape(totalPoints), DataType.FLOAT32)
        val series = time.mul(0.01).sin().add(noise)
        val features = manager.zeros(Shape(totalPoints - tau, tau))
        for (lag in 0 until tau) {
            features[NDIndex(":, {}", lag)] = series[NDIndex("{}:{}", lag, totalPoints - tau + lag)]
        }
        val labels = series[NDIndex("{}:", tau)].reshape(-1, 1)

        val dataset =
            ArrayDataset
                .Builder()
                .setData(features[NDIndex(":{}", nTrain)])
                .optLabels(labels[NDIndex(":{}", nTrain)])
                .setSampling(16, true)
                .build()

        train(getNet(), dataset, 5, 0.01f).use { model ->
            model.newPredictor(NoopTranslator(null)).use { predictor ->
                val holdoutFeatures = features[NDIndex("{}:", nTrain)]
                val actual = labels[NDIndex("{}:", nTrain)].toFloatArray()
                val oneStep = predictor.predict(NDList(holdoutFeatures)).use { it.head().toFloatArray() }

                // Seed the forecast with the last observed window before the holdout.
                val history = series[NDIndex("{}:{}", nTrain, nTrain + tau)].toFloatArray()
                val recursive =
                    recursiveForecast(history, actual.size) { window ->
                        manager.create(window, Shape(1, tau)).use { input ->
                            predictor.predict(NDList(input)).use { it.head().getFloat() }
                        }
                    }

                println("Holdout RMSE over ${actual.size} points")
                println("One-step with observed history: %.4f".format(forecastRmse(actual, oneStep)))
                println("Recursive from the training boundary: %.4f".format(forecastRmse(actual, recursive)))
                println("First holdout predictions (actual, one-step, recursive)")
                for (i in 0 until minOf(10, actual.size)) {
                    println("%.4f  %.4f  %.4f".format(actual[i], oneStep[i], recursive[i]))
                }
            }
        }
    }
}

internal fun recursiveForecast(
    history: FloatArray,
    steps: Int,
    predict: (FloatArray) -> Float,
): FloatArray {
    val window = history.copyOf()
    return FloatArray(steps) {
        val prediction = predict(window)
        window.copyInto(window, startIndex = 1)
        window[window.lastIndex] = prediction
        prediction
    }
}

internal fun forecastRmse(
    actual: FloatArray,
    predictions: FloatArray,
): Double {
    require(actual.isNotEmpty() && actual.size == predictions.size) {
        "RMSE requires the same nonzero number of observations and predictions."
    }
    val squaredError =
        actual.indices.sumOf { index ->
            val error = actual[index].toDouble() - predictions[index]
            error * error
        }
    return sqrt(squaredError / actual.size)
}

/**
 * Trains a sequence model. The caller owns the returned model.
 */
fun train(
    net: SequentialBlock,
    dataset: ArrayDataset,
    numEpochs: Int,
    learningRate: Float,
): Model {
    // Square Loss
    val loss: Loss = Loss.l2Loss()
    val lrt: Tracker = Tracker.fixed(learningRate)
    val adam: Optimizer = Optimizer.adam().optLearningRateTracker(lrt).build()
    val config =
        DefaultTrainingConfig(loss)
            .optOptimizer(adam) // Optimizer (loss function)
            .optInitializer(XavierInitializer(), "")
            .addTrainingListeners(*TrainingListener.Defaults.logging()) // Logging
    val model = Model.newInstance("sequence")
    try {
        model.block = net
        model.newTrainer(config).use { trainer ->
            var initialized = false
            for (epoch in 1..numEpochs) {
                for (batch in trainer.iterateDataset(dataset)) {
                    batch.use {
                        if (!initialized) {
                            trainer.initialize(*batch.data.shapes)
                            initialized = true
                        }
                        EasyTrain.trainBatch(trainer, batch)
                        trainer.step()
                    }
                }

                trainer.notifyListeners { it.onEpoch(trainer) }
                println("Epoch %d".format(epoch))
                println("Training loss %f".format(trainer.trainingResult.trainLoss))
            }
        }
    } catch (failure: Throwable) {
        runCatching { model.close() }.exceptionOrNull()?.let(failure::addSuppressed)
        throw failure
    }
    return model
}

/**
 * Executes getNet.
 */
fun getNet(): SequentialBlock {
    val net = SequentialBlock()
    net.add(Linear.builder().setUnits(10).build())
    net.add(Activation::relu)
    net.add(Linear.builder().setUnits(1).build())
    return net
}

/**
 * Placeholder for a dedicated sequence modeling example container.
 */
internal class Sequence
