package jp.live.ugai.d2j.timemachine

import ai.djl.Device
import ai.djl.ndarray.NDManager
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class TimeMachineDatasetTest {
    @Test
    fun preparesExactlyOneBatchAndReleasesTemporaryArrays() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val builder =
                TimeMachineDataset
                    .Builder()
                    .setManager(manager)
                    .setSampling(2, false)
                    .setSteps(3)
            val vocab = Vocab(emptyList(), 0, emptyList())
            var loads = 0
            val dataset =
                TimeMachineDataset(builder) {
                    loads++
                    (0..6).toList() to vocab
                }

            dataset.prepare()
            dataset.prepare()
            assertEquals(1, loads)
            assertEquals(2L, dataset.size())
            assertEquals(2, manager.managedArrays.size)
            for (batch in dataset.getData(manager)) {
                batch.use {
                    assertArrayEquals(intArrayOf(0, 1, 2, 3, 4, 5), it.data.head().toIntArray())
                    assertArrayEquals(intArrayOf(1, 2, 3, 4, 5, 6), it.labels.head().toIntArray())
                }
            }
        }
    }

    @Test
    fun handlesShortCorporaAndRejectsNonpositiveSteps() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val builder = TimeMachineDataset.Builder().setManager(manager).setSampling(2, false)
            val error = assertThrows(IllegalArgumentException::class.java) { builder.build() }
            assertEquals("numSteps must be positive.", error.message)

            val vocab = Vocab(emptyList(), 0, emptyList())
            val dataset = TimeMachineDataset(builder.setSteps(3)) { (0..5).toList() to vocab }
            dataset.prepare()
            assertEquals(0L, dataset.size())
            assertEquals(vocab, dataset.vocab)
            assertEquals(2, manager.managedArrays.size)
        }
    }
}
