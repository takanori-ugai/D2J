package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class VisionTransformerTest {
    @Test
    fun normalizesEachTokenIndependentlyAndAcceptsDifferentTokenCounts() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = ViTBlock(4, 4, 8, 2, 0f)
            val shape = Shape(1, 3, 4)
            block.initialize(manager, DataType.FLOAT32, shape)
            val store = ParameterStore(manager, false)
            val original = manager.create(floatArrayOf(1f, 2f, 3f, 4f, 2f, 2f, 2f, 2f, 0f, 1f, 0f, 1f), shape)
            val changed = manager.create(floatArrayOf(1f, 2f, 3f, 4f, 20f, 20f, 20f, 20f, 0f, 1f, 0f, 1f), shape)

            for (layer in listOf(block.ln1, block.ln2)) {
                val first = layer.forward(store, NDList(original), false).head().get(0, 0)
                val unchanged = layer.forward(store, NDList(changed), false).head().get(0, 0)
                assertArrayEquals(first.toFloatArray(), unchanged.toFloatArray(), 1e-6f)
                assertEquals(0f, first.mean().getFloat(), 1e-6f)
            }
            val shorter = original[":, :2, :"]
            assertEquals(shorter.shape, block.forward(store, NDList(shorter), false).head().shape)
        }
    }

    @Test
    fun validatesImageResolutionInPatchEmbeddingAndClassifier() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val model = ViT(28, 14, 4, 8, 2, 1, 0f, 0f)
            val valid = manager.ones(Shape(2, 1, 28, 28))
            val wrongSize = manager.ones(Shape(2, 1, 28, 42))
            val store = ParameterStore(manager, false)

            assertThrows(IllegalArgumentException::class.java) {
                model.initialize(manager, DataType.FLOAT32, wrongSize.shape)
            }
            model.initialize(manager, DataType.FLOAT32, valid.shape)

            val patches = model.patchEmbedding.forward(store, NDList(valid), false).head()
            assertEquals(Shape(2, 4, 4), patches.shape)
            assertEquals(patches.shape, model.patchEmbedding.getOutputShapes(arrayOf(valid.shape)).single())
            val logits = model.forward(store, NDList(valid), false).head()
            assertEquals(Shape(2, 10), logits.shape)
            assertEquals(logits.shape, model.getOutputShapes(arrayOf(valid.shape)).single())

            for (block in listOf(model.patchEmbedding, model)) {
                assertThrows(IllegalArgumentException::class.java) {
                    block.getOutputShapes(arrayOf(wrongSize.shape))
                }
                assertThrows(IllegalArgumentException::class.java) {
                    block.forward(store, NDList(wrongSize), false)
                }
            }
        }
    }
}
