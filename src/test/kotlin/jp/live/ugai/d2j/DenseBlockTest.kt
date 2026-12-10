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
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Represents DenseBlockTest.
 */
class DenseBlockTest {
    /**
     * Executes testTransitionBlock.
     */
    @Test
    fun testTransitionBlock() {
        val manager = NDManager.newBaseManager()
        val block = transitionBlock(10)
        val x = manager.randomUniform(0.0f, 1.0f, Shape(4, 23, 8, 8))
        block.initialize(manager, DataType.FLOAT32, x.shape)
        var currentShape = arrayOf(x.shape)
        for (child in block.children.values()) {
            currentShape = child.getOutputShapes(currentShape)
        }
        val expectedShape = Shape(4, 10, 4, 4)
        assertArrayEquals(expectedShape.shape, currentShape[0].shape)
    }

    /**
     * Executes testDenseBlockOutputShape.
     */
    @Test
    fun testDenseBlockOutputShape() {
        val block = DenseBlock(2, 10)
        val input = Shape(4, 3, 8, 8)
        val inputShapes = arrayOf(input)
        val expected = Shape(4, 23, 8, 8)

        assertEquals(expected, block.getOutputShapes(inputShapes).single())
        assertArrayEquals(arrayOf(input), inputShapes)
        assertEquals(expected, block.getOutputShapes(inputShapes).single())
    }

    /**
     * Executes testDenseBlockForward.
     */
    @Test
    fun testDenseBlockForward() {
        val manager = NDManager.newBaseManager()
        val block = DenseBlock(2, 10)
        val x = manager.randomUniform(0.0f, 1.0f, Shape(4, 3, 8, 8))
        block.initialize(manager, DataType.FLOAT32, x.shape)
        val output = block.forward(ai.djl.training.ParameterStore(), ai.djl.ndarray.NDList(x), false).singletonOrThrow()
        val expectedShape = Shape(4, 23, 8, 8)
        assertArrayEquals(expectedShape.shape, output.shape.shape)
    }

    @Test
    fun everyConvolutionInTheForwardPassHasRegisteredParameters() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val block = DenseBlock(2, 3)
            val input = manager.randomUniform(0f, 1f, Shape(2, 2, 4, 4))
            block.initialize(manager, DataType.FLOAT32, input.shape)

            manager.engine.newGradientCollector().use { collector ->
                val output = block.forward(ParameterStore(manager, false), NDList(input), true).head()
                assertArrayEquals(input.toFloatArray(), output[":, :2, :, :"].toFloatArray(), 1e-6f)
                collector.backward(output.sum())
            }

            assertEquals(2, block.children.size())
            val convolutionBiases = block.parameters.filter { "Conv2d_bias" in it.key }
            assertEquals(2, convolutionBiases.size)
            assertTrue(
                convolutionBiases.all {
                    it.value.array.gradient
                        .abs()
                        .sum()
                        .getFloat() > 0f
                },
            )
        }
    }

    @Test
    fun rejectsInvalidConfigurationAndAllowsAnIdentityBlock() {
        assertThrows(IllegalArgumentException::class.java) { DenseBlock(-1, 10) }
        assertThrows(IllegalArgumentException::class.java) { DenseBlock(1, 0) }
        val shape = Shape(2, 3, 4, 5)
        assertEquals(shape, DenseBlock(0, 10).getOutputShapes(arrayOf(shape)).single())
        assertThrows(IllegalArgumentException::class.java) {
            DenseBlock(1, 10).getOutputShapes(arrayOf(Shape(2, 3, 4)))
        }
    }
}
