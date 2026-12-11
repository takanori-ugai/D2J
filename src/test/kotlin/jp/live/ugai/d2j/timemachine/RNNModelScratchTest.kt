package jp.live.ugai.d2j.timemachine

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class RNNModelScratchTest {
    @Test
    fun integerIdsMatchTimeMajorOneHotInputs() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val model =
                RNNModelScratch(
                    2,
                    1,
                    device,
                    { _, _, _ -> NDList() },
                    { _, _, _ -> NDList() },
                    { input, state, _ -> input to state },
                )
            val ids = manager.create(arrayOf(intArrayOf(0, 1, 0), intArrayOf(1, 1, 0)))
            val oneHot = manager.create(floatArrayOf(1f, 0f, 0f, 1f, 0f, 1f, 0f, 1f, 1f, 0f, 1f, 0f)).reshape(3, 2, 2)
            val state = model.beginState(2, device)

            val fromIds = model.forward(ids, state).first
            val fromOneHot = model.forward(oneHot, state).first

            assertEquals(Shape(3, 2, 2), fromIds.shape)
            assertArrayEquals(fromOneHot.toFloatArray(), fromIds.toFloatArray(), 0f)

            val fractionalIds = manager.create(arrayOf(floatArrayOf(0.9f, 1f, 0f)))
            assertThrows(IllegalArgumentException::class.java) {
                model.forward(fractionalIds, state)
            }
        }
    }
}
