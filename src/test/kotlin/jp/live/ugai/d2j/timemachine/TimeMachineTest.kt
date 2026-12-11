package jp.live.ugai.d2j.timemachine

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.loss.Loss
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class TimeMachineTest {
    @Test
    fun predictionReleasesScratchArraysAfterEachCall() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val vocab = Vocab(listOf(listOf("a")), 1, emptyList())
            val model =
                RNNModelScratch(
                    vocab.length(),
                    1,
                    device,
                    { _, _, _ -> NDList() },
                    { _, _, _ -> NDList(manager.zeros(Shape(1, 1))) },
                    { input, state, _ -> input.reshape(1, vocab.length().toLong()) to state },
                )
            val initialArrayCount = manager.managedArrays.size

            repeat(2) {
                assertEquals("aaaa", TimeMachine.predictCh8("aa", 2, model, vocab, device, manager))
                assertEquals(initialArrayCount, manager.managedArrays.size)
            }
        }
    }

    @Test
    fun emptyEpochReportsThatNoTokensWereProcessed() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val empty = manager.create(Shape(0, 2), DataType.INT32)
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(empty)
                    .optLabels(empty)
                    .setSampling(2, false)
                    .build()
            val error =
                assertThrows(IllegalArgumentException::class.java) {
                    TimeMachine.trainEpochCh8(
                        Any(),
                        dataset,
                        Loss.softmaxCrossEntropyLoss(),
                        { _, _ -> error("An empty epoch must not update parameters.") },
                        device,
                        false,
                        manager,
                    )
                }
            assertEquals("Training dataset produced no tokens for this epoch.", error.message)
        }
    }
}
