package jp.live.ugai.d2j.util

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.dataset.ArrayDataset
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class TrainingChapter11Test {
    @Test
    fun recordsThresholdCrossingsAndFinalLossWithPartialBatches() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val features = manager.zeros(Shape(250, 1))
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(features)
                    .optLabels(features)
                    .setSampling(64, false)
                    .build()
            var trainedExamples = 0
            val result =
                TrainingChapter11.trackTraining(
                    dataset.size(),
                    2,
                    batches = { dataset.getData(manager) },
                    trainBatch = { trainedExamples += it.size },
                    evaluate = { trainedExamples.toFloat() },
                )

            assertEquals(listOf(250f, 442f, 500f), result.loss)
            assertEquals(listOf(1.0, 1.0 + 192.0 / 250, 2.0), result.epoch)
            assertEquals(result.loss.size, result.time.size)
            assertTrue(result.time.zipWithNext().all { (earlier, later) -> earlier <= later })
        }
    }

    @Test
    fun recordsFinalRegressionLossBelowTheEvaluationInterval() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val features = manager.ones(Shape(20, 1))
            val labels = manager.zeros(Shape(20, 1))
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(features)
                    .optLabels(labels)
                    .setSampling(8, false)
                    .build()
            val weight = manager.ones(Shape(1, 1))
            val bias = manager.zeros(Shape(1))
            val result =
                TrainingChapter11.trackTraining(
                    dataset.size(),
                    1,
                    batches = { dataset.getData(manager) },
                    trainBatch = {},
                    evaluate = { TrainingChapter11.evaluateLoss(dataset.getData(manager), weight, bias) },
                )

            assertEquals(listOf(0.5f), result.loss)
            assertEquals(listOf(1.0), result.epoch)
            assertEquals(1, result.time.size)
        }
    }
}
