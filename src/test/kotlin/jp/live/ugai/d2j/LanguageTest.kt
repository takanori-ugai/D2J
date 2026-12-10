package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.random.Random

class LanguageTest {
    @Test
    fun randomSamplingSupportsOneStepAndTheLastOffsetWithoutRepeatingBatches() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val lastOffset =
                object : Random() {
                    override fun nextBits(bitCount: Int): Int = 0

                    override fun nextInt(until: Int): Int = until - 1
                }
            val corpus = List(14) { it }

            val batches = seqDataIterRandom(corpus, 2, 2, manager, lastOffset)
            assertEquals(3, batches.size)
            val starts =
                batches.flatMap { batch ->
                    batch[0]
                        .toIntArray()
                        .toList()
                        .chunked(2)
                        .map { it.first() }
                }
            assertEquals(listOf(1, 3, 5, 7, 9, 11), starts.sorted())
            batches.forEach { assertShiftedTargets(it, Shape(2, 2)) }

            val oneStep = seqDataIterRandom(corpus.take(3), 2, 1, manager, lastOffset)
            assertEquals(1, oneStep.size)
            assertShiftedTargets(oneStep.single(), Shape(2, 1))
        }
    }

    @Test
    fun sequentialSamplingContinuesEachRowAcrossBatches() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val batches = seqDataIterSequential(List(10) { it }, 2, 2, manager)
            assertEquals(2, batches.size)
            val offset = batches[0][0].getInt(0, 0)
            assertTrue(offset in 0..1)
            assertArrayEquals(intArrayOf(offset, offset + 1, offset + 4, offset + 5), batches[0][0].toIntArray())
            assertArrayEquals(intArrayOf(offset + 2, offset + 3, offset + 6, offset + 7), batches[1][0].toIntArray())
            batches.forEach { assertShiftedTargets(it, Shape(2, 2)) }
        }
    }

    @Test
    fun bothSamplersRejectInvalidSettingsAndSkipIncompleteBatches() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val samplers =
                listOf<(List<Int>, Int, Int, NDManager) -> List<NDList>>(::seqDataIterRandom, ::seqDataIterSequential)
            for (sample in samplers) {
                assertTrue(sample(emptyList(), 2, 1, manager).isEmpty())
                assertTrue(sample(listOf(0, 1), 2, 1, manager).isEmpty())
                assertThrows(IllegalArgumentException::class.java) { sample(listOf(0, 1), 0, 1, manager) }
                assertThrows(IllegalArgumentException::class.java) { sample(listOf(0, 1), 1, 0, manager) }
            }
        }
    }

    private fun assertShiftedTargets(
        batch: NDList,
        shape: Shape,
    ) {
        assertEquals(shape, batch[0].shape)
        assertEquals(shape, batch[1].shape)
        val inputs = batch[0].toIntArray()
        assertArrayEquals(IntArray(inputs.size) { inputs[it] + 1 }, batch[1].toIntArray())
    }
}
