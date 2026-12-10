package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Block
import ai.djl.nn.Parameter
import ai.djl.nn.convolutional.Conv1d
import ai.djl.nn.core.Linear
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.ConstantInitializer
import ai.djl.training.initializer.Initializer
import ai.djl.training.initializer.NormalInitializer
import ai.djl.util.PairList
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

class SelectiveState(
    private val width: Long,
    private val rank: Long,
    private val states: Long = 16,
    private val selective: Boolean = true,
    private val zeroOrder: Boolean = false,
) : AbstractBlock(1) {
    private fun parameter(
        name: String,
        shape: Shape,
        initializer: Initializer,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(shape)
                .optInitializer(initializer)
                .build(),
        )

    private val rates = parameter("logRate", Shape(width, states), ConstantInitializer(0f))
    private val skip = parameter("skip", Shape(width), ConstantInitializer(1f))
    private val write = if (selective) null else parameter("write", Shape(width, states), ConstantInitializer(1f))
    private val read = if (selective) null else parameter("read", Shape(width, states), NormalInitializer(1f / sqrt(states.toFloat())))
    private val bias = if (selective) null else parameter("step", Shape(width), ConstantInitializer(0f))
    private val reduced =
        if (selective) {
            addChildBlock(
                "reduce",
                Linear
                    .builder()
                    .setUnits(rank)
                    .optBias(false)
                    .build(),
            )
        } else {
            null
        }
    private val step = if (selective) addChildBlock("stepProj", Linear.builder().setUnits(width).build()) else null
    private val writeProj =
        if (selective) {
            addChildBlock(
                "writeProj",
                Linear
                    .builder()
                    .setUnits(states)
                    .optBias(false)
                    .build(),
            )
        } else {
            null
        }
    private val readProj =
        if (selective) {
            addChildBlock(
                "readProj",
                Linear
                    .builder()
                    .setUnits(states)
                    .optBias(false)
                    .build(),
            )
        } else {
            null
        }

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        if (selective) {
            reduced!!.initialize(manager, dataType, *inputShapes)
            val shape = inputShapes[0]
            step!!.initialize(manager, dataType, Shape(shape[0], shape[1], rank))
            writeProj!!.initialize(manager, dataType, *inputShapes)
            readProj!!.initialize(manager, dataType, *inputShapes)
        }
    }

    fun initializeDynamics(manager: NDManager) {
        rates.array.set(FloatArray((width * states).toInt()) { ln(1.0 + it % states).toFloat() })
        val rng = Random(77)
        val initial =
            FloatArray(width.toInt()) {
                val dt = kotlin.math.exp(rng.nextDouble(ln(1e-3), ln(1e-1)))
                ln(Math.expm1(dt)).toFloat()
            }
        if (selective) {
            step!!
                .parameters
                .get("bias")
                .array
                .set(initial)
            step.parameters.get("weight").array.set(
                manager
                    .randomUniform(
                        -1f / sqrt(rank.toFloat()),
                        1f / sqrt(rank.toFloat()),
                        step.parameters
                            .get("weight")
                            .array.shape,
                    ).toFloatArray(),
            )
        } else {
            bias!!.array.set(initial)
        }
    }

    override fun getOutputShapes(inputShapes: Array<Shape>) = inputShapes

    fun coefficients(
        x: NDArray,
        store: ParameterStore,
        training: Boolean,
    ): kotlin.Pair<NDArray, NDArray> {
        fun run(
            block: Block,
            input: NDArray,
        ) = block.forward(store, NDList(input), training).head()

        fun value(p: Parameter) = store.getValue(p, x.device, training)
        val dt = Activation.softPlus(if (selective) run(step!!, run(reduced!!, x)) else value(bias!!))
        val b = if (selective) run(writeProj!!, x).expandDims(-2) else value(write!!)
        val rate = value(rates).exp().neg()
        val logs = dt.expandDims(-1).mul(rate)
        val stepWeight = if (zeroOrder) logs.exp().sub(1f).div(rate) else dt.expandDims(-1)
        val writes = x.expandDims(-1).mul(stepWeight).mul(b)
        return logs.broadcast(writes.shape) to writes
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val x = inputs.head()
        val (logs, writes) = coefficients(x, store, training)
        val states = linearScan(logs.exp(), writes)
        val c =
            if (selective) {
                readProj!!.forward(store, inputs, training).head().expandDims(-2)
            } else {
                store.getValue(read!!, x.device, training)
            }
        return NDList(states.mul(c).sum(intArrayOf(-1)).add(x.mul(store.getValue(skip, x.device, training))))
    }
}

class Mamba(
    private val width: Long,
    selective: Boolean = true,
) : AbstractBlock(1) {
    private val hidden = 2 * width
    private val input =
        addChildBlock(
            "input",
            Linear
                .builder()
                .setUnits(2 * hidden)
                .optBias(false)
                .build(),
        )
    private val convolution =
        addChildBlock(
            "conv",
            Conv1d
                .builder()
                .setFilters(hidden.toInt())
                .optGroups(hidden.toInt())
                .setKernelShape(Shape(4))
                .optPadding(Shape(3))
                .build(),
        )
    val ssm = addChildBlock("state", SelectiveState(hidden, (width + 15) / 16, selective = selective))
    private val output =
        addChildBlock(
            "output",
            Linear
                .builder()
                .setUnits(width)
                .optBias(false)
                .build(),
        )

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val (batch, time) = inputShapes[0].shape
        input.initialize(manager, dataType, *inputShapes)
        convolution.initialize(manager, dataType, Shape(batch, hidden, time))
        ssm.initialize(manager, dataType, Shape(batch, time, hidden))
        ssm.initializeDynamics(manager)
        output.initialize(manager, dataType, Shape(batch, time, hidden))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>) = inputShapes

    fun preState(
        x: NDArray,
        store: ParameterStore,
        training: Boolean,
    ): kotlin.Pair<NDArray, NDArray> {
        val full = input.forward(store, NDList(x), training).head()
        val u = full.get(NDIndex(":,:,0:{}", hidden)).transpose(0, 2, 1)
        val smoothed =
            convolution
                .forward(store, NDList(u), training)
                .head()
                .get(NDIndex(":,:,0:{}", x.shape[1]))
                .transpose(0, 2, 1)
        val gate = full.get(NDIndex(":,:,{}:{}", hidden, 2 * hidden))
        return Activation.swish(smoothed, 1f) to gate
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val (u, gate) = preState(inputs.head(), store, training)
        val y = ssm.forward(store, NDList(u), training).head().mul(Activation.swish(gate, 1f))
        return output.forward(store, NDList(y), training)
    }
}

fun scanAdjoint(
    decay: NDArray,
    hidden: NDArray,
    upstream: NDArray,
): kotlin.Pair<NDArray, NDArray> {
    val time = hidden.shape[1]
    val tail = timeRange(decay, 0, 1).onesLike()
    val next = NDArrays.concat(NDList(timeRange(decay, 1, time), tail), 1)
    val gradient = linearScan(next.flip(1), upstream.flip(1)).flip(1)
    val previous = NDArrays.concat(NDList(timeRange(hidden, 0, 1).zerosLike(), timeRange(hidden, 0, time - 1)), 1)
    return gradient.mul(previous) to gradient
}
