package jp.live.ugai.d2j.book

import kotlin.math.abs
import kotlin.random.Random

data class Transition(
    val probability: Double,
    val state: Int,
    val reward: Double,
)

/** Finite MDP with probabilities indexed by state, action, then next state. */
class TabularMdp(
    private val probabilities: Array<Array<DoubleArray>>,
    private val rewards: Array<DoubleArray>,
    val discount: Double,
) {
    val states = rewards.size
    val actions = rewards.firstOrNull()?.size ?: 0

    init {
        require(states > 0 && actions > 0 && discount in 0.0..1.0)
        require(rewards.all { it.size == actions && it.all(Double::isFinite) })
        require(
            probabilities.size == states &&
                probabilities.all { row ->
                    row.size == actions &&
                        row.all { p ->
                            p.size == states && p.all { it in 0.0..1.0 } && abs(p.sum() - 1.0) <= 1e-9
                        }
                },
        )
    }

    fun backup(values: DoubleArray): Array<DoubleArray> {
        require(values.size == states)
        return Array(states) { state ->
            DoubleArray(actions) { action ->
                rewards[state][action] + discount *
                    values.indices.sumOf { next ->
                        probabilities[state][action][next] * values[next]
                    }
            }
        }
    }

    /** Solve the Bellman equation for a fixed stochastic policy. */
    fun policyValue(policy: Array<DoubleArray>): DoubleArray {
        require(discount < 1.0)
        validatePolicy(policy)
        val transitions =
            Array(states) { state ->
                DoubleArray(states) { next ->
                    if (state == next) {
                        0.0
                    } else {
                        discount *
                            policy[state].indices.sumOf { action ->
                                policy[state][action] * probabilities[state][action][next]
                            }
                    }
                }
            }
        val expected =
            DoubleArray(states) { state ->
                policy[state].indices.sumOf { action -> policy[state][action] * rewards[state][action] }
            }
        // Each Bellman row has sum 1 - discount. Track that sum during elimination
        // so a small pivot is never formed by subtracting nearly equal numbers.
        val rowSum = DoubleArray(states) { 1.0 - discount }
        for (state in 0 until states) {
            val remaining = state + 1 until states
            val pivot = rowSum[state] + remaining.sumOf { transitions[state][it] }
            rowSum[state] /= pivot
            expected[state] /= pivot
            for (next in remaining) transitions[state][next] /= pivot
            for (row in remaining) {
                val weight = transitions[row][state]
                rowSum[row] += weight * rowSum[state]
                expected[row] += weight * expected[state]
                for (next in remaining) {
                    if (next != row) transitions[row][next] += weight * transitions[state][next]
                }
            }
        }
        for (state in states - 1 downTo 0) {
            expected[state] += (state + 1 until states).sumOf { transitions[state][it] * expected[it] }
        }
        return expected
    }

    internal fun validatePolicy(policy: Array<DoubleArray>) {
        require(
            policy.size == states &&
                policy.all { row ->
                    row.size == actions && row.all { it in 0.0..1.0 } && abs(row.sum() - 1.0) <= 1e-9
                },
        )
    }

    companion object {
        /** Convert explicit outcome lists, including several outcomes with the same next state. */
        fun fromTransitions(
            table: List<List<List<Transition>>>,
            discount: Double,
        ): TabularMdp {
            val probabilities = Array(table.size) { state -> Array(table[state].size) { DoubleArray(table.size) } }
            val rewards = Array(table.size) { state -> DoubleArray(table[state].size) }
            for ((state, actions) in table.withIndex()) {
                for ((action, outcomes) in actions.withIndex()) {
                    for (outcome in outcomes) {
                        require(outcome.state in table.indices && outcome.probability in 0.0..1.0)
                        probabilities[state][action][outcome.state] += outcome.probability
                        require(outcome.reward.isFinite())
                        rewards[state][action] += outcome.probability * outcome.reward
                    }
                    val row = probabilities[state][action]
                    val total = row.sum()
                    require(abs(total - 1.0) <= 1e-9)
                    for (next in row.indices) row[next] /= total
                    rewards[state][action] /= total
                }
            }
            return TabularMdp(probabilities, rewards, discount)
        }
    }
}

fun valueIteration(
    mdp: TabularMdp,
    iterations: Int,
): List<DoubleArray> {
    var values = DoubleArray(mdp.states)
    return List(iterations) {
        values = mdp.backup(values).map { it.max() }.toDoubleArray()
        values
    }
}

fun policyEvaluation(
    mdp: TabularMdp,
    policy: Array<DoubleArray>,
    iterations: Int,
): List<DoubleArray> {
    mdp.validatePolicy(policy)
    var values = DoubleArray(mdp.states)
    return List(iterations) {
        val choices = mdp.backup(values)
        values =
            DoubleArray(mdp.states) { state ->
                choices[state].indices.sumOf { action -> choices[state][action] * policy[state][action] }
            }
        values
    }
}

data class EnvironmentStep(
    val state: Int,
    val reward: Double,
    val terminated: Boolean,
    val truncated: Boolean = false,
) {
    val done: Boolean get() = terminated || truncated
}

interface TabularEnvironment {
    fun reset(seed: Int? = null): Int

    fun step(action: Int): EnvironmentStep
}

fun evaluate(
    env: TabularEnvironment,
    episodes: Int,
    discount: Double = 1.0,
    rng: Random = Random.Default,
    policy: (state: Int, random: Random) -> Int,
): Double {
    require(episodes > 0 && discount in 0.0..1.0)
    var total = 0.0
    repeat(episodes) {
        var state = env.reset()
        var factor = 1.0
        do {
            val transition = env.step(policy(state, rng))
            state = transition.state
            total += factor * transition.reward
            factor *= discount
        } while (!transition.done)
    }
    return total / episodes
}

fun epsilonGreedy(
    values: DoubleArray,
    epsilon: Double,
    rng: Random,
): Int {
    require(values.isNotEmpty() && epsilon in 0.0..1.0)
    if (rng.nextDouble() < epsilon) return rng.nextInt(values.size)
    val maximum = values.max()
    val ties = values.indices.filter { values[it] == maximum }
    return ties.random(rng)
}

fun linearSchedule(
    start: Double,
    end: Double,
    steps: Int,
): (Int) -> Double {
    require(steps > 0)
    return { step -> end + (start - end) * (1.0 - step.toDouble() / steps).coerceIn(0.0, 1.0) }
}

/** Learn in place and yield the undiscounted return of each completed episode. */
fun qLearning(
    seed: Int,
    values: Array<DoubleArray>,
    visits: Array<IntArray>,
    env: TabularEnvironment,
    episodes: Int,
    discount: Double,
    alpha: (Int) -> Double = { 1.0 / (1 + 0.1 * it) },
    epsilon: (Int) -> Double = linearSchedule(1.0, 0.05, maxOf(1, episodes / 2)),
): Sequence<Double> =
    sequence {
        require(episodes >= 0 && discount in 0.0..1.0)
        require(values.size == visits.size && values.indices.all { values[it].size == visits[it].size })
        val rng = Random(seed)
        env.reset(seed)
        repeat(episodes) { episode ->
            var state = env.reset()
            var total = 0.0
            do {
                val action = epsilonGreedy(values[state], epsilon(episode), rng)
                val transition = env.step(action)
                val continuation = if (transition.terminated) 0.0 else discount * values[transition.state].max()
                val error = transition.reward + continuation - values[state][action]
                values[state][action] += alpha(++visits[state][action]) * error
                state = transition.state
                total += transition.reward
            } while (!transition.done)
            yield(total)
        }
    }
