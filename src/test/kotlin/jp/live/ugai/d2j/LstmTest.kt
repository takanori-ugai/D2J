package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.recurrent.LSTM
import ai.djl.training.dataset.ArrayDataset
import jp.live.ugai.d2j.timemachine.RNNModelScratch
import jp.live.ugai.d2j.timemachine.TimeMachine
import jp.live.ugai.d2j.timemachine.Vocab
import jp.live.ugai.d2j.util.NDArrayUtils
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class LstmTest {
    @Test
    fun trainsAcrossBatchesAndGeneratesFromOneCharacter() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val vocab = Vocab(listOf(listOf("t", "i", "m", "e", " ", "r", "a", "v", "l")), 1, emptyList())
            val layer =
                LSTM
                    .builder()
                    .setNumLayers(1)
                    .setStateSize(4)
                    .optReturnState(true)
                    .optBatchFirst(false)
                    .build()
            val net = RNNModel(layer, vocab.length())
            val features =
                manager.create(
                    arrayOf(intArrayOf(1, 2, 3), intArrayOf(2, 3, 4), intArrayOf(3, 4, 5), intArrayOf(4, 5, 6), intArrayOf(5, 6, 7)),
                )
            val labels =
                manager.create(
                    arrayOf(intArrayOf(2, 3, 4), intArrayOf(3, 4, 5), intArrayOf(4, 5, 6), intArrayOf(5, 6, 7), intArrayOf(6, 7, 8)),
                )
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(features)
                    .optLabels(labels)
                    .setSampling(2, false)
                    .build()
            net.initialize(manager, DataType.FLOAT32, Shape(2, 3))
            val weights = net.parameters.valueAt(0).array
            val before = weights.duplicate()

            TimeMachine.trainCh8(net, dataset, vocab, 1, 2, device, false, manager)

            assertTrue(
                weights
                    .sub(before)
                    .abs()
                    .max()
                    .getFloat() > 0f,
            )
            val generated = TimeMachine.predictCh8("t", 2, net, vocab, device, manager)
            assertTrue(generated.startsWith("t"))
            assertTrue(generated.length > 1)
            assertThrows(IllegalArgumentException::class.java) {
                TimeMachine.predictCh8("", 2, net, vocab, device, manager)
            }
        }
    }

    @Test
    fun scratchLstmTrainsOverConsecutiveBatches() {
        val device = Device.cpu()
        NDManager.newBaseManager(device).use { manager ->
            val vocab = Vocab(listOf(listOf("t", "i", "m", "e", " ")), 1, emptyList())
            val net =
                RNNModelScratch(
                    vocab.length(),
                    2,
                    device,
                    { vocabSize, hidden, arrayDevice ->
                        NDList().apply {
                            repeat(4) { addAll(NDArrayUtils.three(manager, vocabSize, hidden, arrayDevice)) }
                            add(NDArrayUtils.normal(manager, Shape(hidden.toLong(), vocabSize.toLong()), arrayDevice))
                            add(manager.zeros(Shape(vocabSize.toLong())))
                            forEach { it.setRequiresGradient(true) }
                        }
                    },
                    { batch, hidden, _ ->
                        val shape = Shape(batch.toLong(), hidden.toLong())
                        NDList(manager.zeros(shape), manager.zeros(shape))
                    },
                    ::lstmScratch,
                )
            val data = manager.create(arrayOf(intArrayOf(1, 2), intArrayOf(2, 3), intArrayOf(3, 4), intArrayOf(4, 5)))
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(data)
                    .optLabels(data)
                    .setSampling(2, false)
                    .build()
            val outputWeights = net.params[12]
            val before = outputWeights.duplicate()

            TimeMachine.trainCh8(net, dataset, vocab, 1, 2, device, false, manager)

            assertTrue(
                outputWeights
                    .sub(before)
                    .abs()
                    .max()
                    .getFloat() > 0f,
            )
        }
    }

    @Test
    fun scratchLstmRejectsZeroStepsAndKeepsTheExpectedCellState() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val shape = Shape(1, 1)
            val parameters = NDList(List(14) { manager.zeros(shape) })
            val state = NDList(manager.zeros(shape), manager.ones(shape))

            assertThrows(IllegalArgumentException::class.java) {
                lstmScratch(manager.zeros(Shape(0, 1, 1)), state, parameters)
            }
            val (_, nextState) = lstmScratch(manager.zeros(Shape(1, 1, 1)), state, parameters)
            assertEquals(0.5f, nextState[1].getFloat(0, 0), 1e-6f)
        }
    }
}
