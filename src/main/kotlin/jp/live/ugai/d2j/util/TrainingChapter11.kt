package jp.live.ugai.d2j.util

import ai.djl.Model
import ai.djl.basicdataset.tabular.AirfoilRandomAccess
import ai.djl.metric.Metrics
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Parameter
import ai.djl.nn.SequentialBlock
import ai.djl.nn.core.Linear
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.EasyTrain
import ai.djl.training.dataset.Batch
import ai.djl.training.dataset.Dataset
import ai.djl.training.initializer.NormalInitializer
import ai.djl.training.listener.TrainingListener
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import jp.live.ugai.d2j.util.Training.linreg
import jp.live.ugai.d2j.util.Training.squaredLoss
import org.jetbrains.letsPlot.geom.geomLine
import org.jetbrains.letsPlot.ggsize
import org.jetbrains.letsPlot.intern.Plot
import org.jetbrains.letsPlot.letsPlot

/**
 * Singleton for TrainingChapter11.
 */
object TrainingChapter11 {
    /**
     * Executes getDataCh11.
     */
    fun getDataCh11(
        batchSize: Int,
        n: Int,
    ): AirfoilRandomAccess {
        // Load data
        val airfoil =
            AirfoilRandomAccess
                .builder()
                .optUsage(Dataset.Usage.TRAIN)
                .setSampling(batchSize, true)
                .optNormalize(true)
                .optLimit(n.toLong())
                .build()
        // Prepare Data
        airfoil.prepare()
        return airfoil
    }

    /**
     * Executes evaluateLoss.
     */
    fun evaluateLoss(
        dataIterator: Iterable<Batch>,
        w: NDArray,
        b: NDArray,
    ): Float = Training.evaluateLoss({ linreg(it, w, b) }, dataIterator, ::squaredLoss)

    /**
     * Executes plotLossEpoch.
     */
    fun plotLossEpoch(
        loss: List<Number>,
        epoch: List<Number>,
    ): Plot {
        var data =
            mapOf(
                "epoch" to epoch,
                "loss" to loss,
            )
        var plot = letsPlot()
        plot +=
            geomLine(data = data) {
                x = "epoch"
                y = "loss"
            }
        return (plot + ggsize(500, 400))
    }

    /**
     * Executes trainCh11.
     */
    fun trainCh11(
        trainer: (NDList, NDList, MutableMap<String, Float>) -> Unit,
        states: NDList,
        hyperparams: MutableMap<String, Float>,
        dataset: AirfoilRandomAccess,
        featureDim: Int,
        numEpochs: Int,
    ): LossTime =
        NDManager.newBaseManager().use { manager ->
            val w = manager.randomNormal(0f, 0.01f, Shape(featureDim.toLong(), 1L), DataType.FLOAT32)
            val b = manager.zeros(Shape(1))
            w.setRequiresGradient(true)
            b.setRequiresGradient(true)
            val params = NDList(w, b)

            trackTraining(
                dataset.size(),
                numEpochs,
                batches = { dataset.getData(manager) },
                trainBatch = { batch ->
                    manager.engine.newGradientCollector().use { collector ->
                        val predictions = linreg(batch.data.head(), params[0], params[1])
                        collector.backward(squaredLoss(predictions, batch.labels.head()).mean())
                    }
                    trainer(params, states, hyperparams)
                },
                evaluate = { evaluateLoss(dataset.getData(manager), params[0], params[1]) },
            )
        }

    /**
     * Executes trainConciseCh11.
     */
    fun trainConciseCh11(
        sgd: Optimizer?,
        dataset: AirfoilRandomAccess,
        numEpochs: Int,
    ): LossTime =
        Model.newInstance("concise implementation").use { model ->
            val net = SequentialBlock()
            net.add(Linear.builder().setUnits(1).build())
            net.setInitializer(NormalInitializer(), Parameter.Type.WEIGHT)
            model.block = net
            val config =
                DefaultTrainingConfig(Loss.l2Loss())
                    .optOptimizer(sgd)
                    .optDevices(model.ndManager.engine.getDevices(1))
                    .also { cfg ->
                        TrainingListener.Defaults.logging().forEach { cfg.addTrainingListeners(it) }
                    }

            model.newTrainer(config).use { trainer ->
                trainer.initialize(Shape(1, dataset.columnNames.size.toLong()))
                trainer.metrics = Metrics()
                trackTraining(
                    dataset.size(),
                    numEpochs,
                    batches = { trainer.iterateDataset(dataset) },
                    trainBatch = { batch ->
                        EasyTrain.trainBatch(trainer, batch)
                        trainer.step()
                    },
                    evaluate = {
                        Training.evaluateLoss(
                            { trainer.evaluate(NDList(it)).head() },
                            trainer.iterateDataset(dataset),
                            ::squaredLoss,
                        )
                    },
                )
            }
        }

    internal fun trackTraining(
        datasetSize: Long,
        numEpochs: Int,
        batches: () -> Iterable<Batch>,
        trainBatch: (Batch) -> Unit,
        evaluate: () -> Float,
    ): LossTime {
        require(datasetSize > 0) { "Training dataset must contain examples." }
        require(numEpochs > 0) { "numEpochs must be positive." }

        val losses = mutableListOf<Float>()
        val epochs = mutableListOf<Double>()
        val stopWatch = StopWatch()
        val evaluationInterval = 200L
        var totalExamples = 0L
        var lastEvaluation = 0L
        var epochPosition = 0.0

        fun recordLoss() {
            stopWatch.stop()
            losses.add(evaluate())
            epochs.add(epochPosition)
            lastEvaluation = totalExamples
            stopWatch.start()
        }

        repeat(numEpochs) { completedEpochs ->
            var epochExamples = 0L
            for (batch in batches()) {
                val batchSize =
                    batch.use {
                        trainBatch(it)
                        it.size
                    }
                epochExamples += batchSize
                totalExamples += batchSize
                epochPosition = completedEpochs + epochExamples.toDouble() / datasetSize
                if (totalExamples / evaluationInterval > lastEvaluation / evaluationInterval) {
                    recordLoss()
                }
            }
            require(epochExamples > 0) { "Training epoch produced no examples." }
        }
        if (lastEvaluation < totalExamples) recordLoss()

        System.out.printf("loss: %.3f, %.3f sec/epoch%n", losses.last(), stopWatch.sum() / numEpochs)
        return LossTime(epochs, losses, stopWatch.cumsum())
    }
}

/**
 * Represents LossTime.
 * @property epoch The epoch.
 * @property loss The loss.
 * @property time The time.
 */
class LossTime(
    /**
     * The epoch.
     */
    val epoch: List<Number>,
    /**
     * The loss.
     */
    val loss: List<Number>,
    /**
     * The time.
     */
    val time: List<Double>,
)
