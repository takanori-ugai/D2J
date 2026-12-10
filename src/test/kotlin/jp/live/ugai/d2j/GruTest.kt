package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import ai.djl.training.dataset.ArrayDataset
import jp.live.ugai.d2j.timemachine.TimeMachine
import jp.live.ugai.d2j.timemachine.Vocab
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class GruTest {
    @Test
    fun scratchGruRejectsZeroStepsAndUpdatesHiddenState() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val parameters = NDList(List(11) { manager.zeros(Shape(1, 1)) })
            val state = NDList(manager.ones(Shape(1, 1)))

            assertThrows(IllegalArgumentException::class.java) {
                gruScratch(manager.zeros(Shape(0, 1, 1)), state, parameters)
            }
            val (logits, nextState) = gruScratch(manager.zeros(Shape(2, 1, 1)), state, parameters)
            assertEquals(Shape(2, 1), logits.shape)
            assertArrayEquals(floatArrayOf(0.25f), nextState.head().toFloatArray(), 1e-6f)
        }
    }

    @Test
    fun trainsAndGeneratesWithScratchGru() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val vocab = Vocab(listOf(listOf("t", "i", "m", "e", " ")), 1, emptyList())
            val net = createScratchGru(manager, vocab.length(), 2, device)
            val features = manager.create(arrayOf(intArrayOf(1, 2), intArrayOf(2, 3), intArrayOf(3, 4), intArrayOf(4, 5)))
            val labels = manager.create(arrayOf(intArrayOf(2, 3), intArrayOf(3, 4), intArrayOf(4, 5), intArrayOf(5, 1)))
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(features)
                    .optLabels(labels)
                    .setSampling(2, false)
                    .build()
            val projection = net.params[9]
            val before = projection.duplicate()

            TimeMachine.trainCh8(net, dataset, vocab, 1, 1, device, false, manager)

            assertTrue(
                projection
                    .sub(before)
                    .abs()
                    .max()
                    .getFloat() > 0f,
            )
            val generated = TimeMachine.predictCh8("t", 2, net, vocab, device, manager)
            assertTrue(generated.startsWith("t") && generated.length > 1)
        }
    }
}
