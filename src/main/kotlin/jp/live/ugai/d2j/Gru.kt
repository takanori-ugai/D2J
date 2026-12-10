package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.Activation
import ai.djl.nn.recurrent.GRU
import jp.live.ugai.d2j.timemachine.RNNModelScratch
import jp.live.ugai.d2j.timemachine.TimeMachine.trainCh8
import jp.live.ugai.d2j.timemachine.TimeMachineDataset
import jp.live.ugai.d2j.util.NDArrayUtils

/**
 * Trains scratch and DJL GRU language models on the Time Machine corpus.
 */
fun main() =
    NDManager.newBaseManager().use { manager ->

        val batchSize = 32
        val numSteps = 35

        val dataset =
            TimeMachineDataset
                .Builder()
                .setManager(manager)
                .setMaxTokens(10000)
                .setSampling(batchSize, false)
                .setSteps(numSteps)
                .build()
        dataset.prepare()
        val vocab = dataset.vocab

        val vocabSize = vocab!!.length()
        val numHiddens = 256
        val device = manager.device
        val numEpochs = Integer.getInteger("MAX_EPOCH", 500)

        val lr = 1

        println("Scratch GRU")
        val modelScratch = createScratchGru(manager, vocabSize, numHiddens, device)
        trainCh8(modelScratch, dataset, vocab, lr, numEpochs, device, false, manager)

        println("DJL GRU")
        val gruLayer =
            GRU
                .builder()
                .setNumLayers(1)
                .setStateSize(numHiddens)
                .optReturnState(true)
                .optBatchFirst(false)
                .build()
        val modelConcise = RNNModel(gruLayer, vocab.length())
        trainCh8(modelConcise, dataset, vocab, lr, numEpochs, device, false, manager)
    }

internal fun createScratchGru(
    manager: NDManager,
    vocabSize: Int,
    numHiddens: Int,
    device: Device,
): RNNModelScratch =
    RNNModelScratch(
        vocabSize,
        numHiddens,
        device,
        { vocab, hidden, parameterDevice ->
            NDList().apply {
                // Gate order: update, reset, then candidate state.
                repeat(3) { addAll(NDArrayUtils.three(manager, vocab, hidden, parameterDevice)) }
                add(NDArrayUtils.normal(manager, Shape(hidden.toLong(), vocab.toLong()), parameterDevice))
                add(manager.zeros(Shape(vocab.toLong()), DataType.FLOAT32, parameterDevice))
                forEach { it.setRequiresGradient(true) }
            }
        },
        { batch, hidden, stateDevice ->
            NDList(manager.zeros(Shape(batch.toLong(), hidden.toLong()), DataType.FLOAT32, stateDevice))
        },
        ::gruScratch,
    )

internal fun gruScratch(
    inputs: NDArray,
    state: NDList,
    params: NDList,
): Pair<NDArray, NDList> {
    require(inputs.shape.dimension() == 3 && inputs.size(0) > 0) {
        "Scratch GRU expects [steps, batch, features] with at least one time step."
    }
    val weightXz = params[0]
    val weightHz = params[1]
    val biasZ = params[2]
    val weightXr = params[3]
    val weightHr = params[4]
    val biasR = params[5]
    val weightXh = params[6]
    val weightHh = params[7]
    val biasH = params[8]
    val weightHq = params[9]
    val biasQ = params[10]
    var hiddenState = state[0]
    val outputs = NDList()
    for (i in 0 until inputs.size(0)) {
        val inputStep = inputs[i]
        val updateGate = Activation.sigmoid(inputStep.dot(weightXz).add(hiddenState.dot(weightHz).add(biasZ)))
        val resetGate = Activation.sigmoid(inputStep.dot(weightXr).add(hiddenState.dot(weightHr).add(biasR)))
        val candidateState =
            Activation.tanh(inputStep.dot(weightXh).add(resetGate.mul(hiddenState).dot(weightHh).add(biasH)))
        hiddenState = updateGate.mul(hiddenState).add(updateGate.mul(-1).add(1).mul(candidateState))
        val outputStep = hiddenState.dot(weightHq).add(biasQ)
        outputs.add(outputStep)
    }
    return Pair(
        if (outputs.size > 1) NDArrays.concat(outputs) else outputs[0],
        NDList(hiddenState),
    )
}

/**
 * Placeholder for a dedicated GRU example container.
 */
internal class Gru
