package jp.live.ugai.d2j.util

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class TrainingTest {
    @Test
    fun accuracyComparesColumnLabelsWithoutBroadcasting() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val scores = manager.create(arrayOf(floatArrayOf(2f, 1f), floatArrayOf(1f, 2f)))
            val swappedLabels = manager.create(intArrayOf(1, 0)).reshape(2, 1)
            val singletonPredictions = manager.create(intArrayOf(0, 1)).reshape(2, 1)

            assertEquals(0f, Training.accuracy(scores, swappedLabels))
            assertEquals(2f, Training.accuracy(scores, manager.create(intArrayOf(0, 1))))
            assertEquals(0f, Training.accuracy(singletonPredictions, swappedLabels.reshape(2)))
            assertThrows(IllegalArgumentException::class.java) {
                Training.accuracy(scores, manager.create(intArrayOf(0)))
            }
        }
    }

    @Test
    fun sgdValidatesBatchSizeAndReleasesTemporaryGradients() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val param = manager.create(2f)
            val params = NDList(param)
            manager.newSubManager().use { scope ->
                assertThrows(IllegalArgumentException::class.java) { Training.sgd(params, 0.5f, 0) }
                assertThrows(IllegalArgumentException::class.java) { Training.sgd(params, 0.5f, -1, scope) }
                param.setRequiresGradient(true)

                for (useScope in listOf(false, true)) {
                    manager.engine.newGradientCollector().use { collector ->
                        param.mul(2f).use { collector.backward(it) }
                    }
                    val arrayCount = manager.managedArrays.size
                    if (useScope) {
                        Training.sgd(params, 0.5f, 2, scope)
                        assertEquals(0, scope.managedArrays.size)
                    } else {
                        Training.sgd(params, 0.5f, 2)
                    }
                    assertEquals(arrayCount, manager.managedArrays.size)
                }
                assertEquals(1f, param.getFloat(), 1e-6f)
            }
        }
    }

    @Test
    fun evaluationRejectsEmptyData() {
        assertThrows(IllegalArgumentException::class.java) {
            Training.evaluateAccuracy({ it }, emptyList())
        }
        assertThrows(IllegalArgumentException::class.java) {
            Training.evaluateLoss({ it }, emptyList(), Training::squaredLoss)
        }
    }
}
