package jp.live.ugai.d2j

import ai.djl.ndarray.NDManager
import jp.live.ugai.d2j.util.NMT

/**
 * Displays the translation corpus and a prepared batch.
 */
fun main() {
    val rawText = NMT.readDataNMT()
    println(rawText.take(75))
    val text = NMT.preprocessNMT(rawText)
    println(text.take(80))

    val (source, target) = NMT.tokenizeNMT(text, 5)
    source.forEach(::println)
    target.forEach(::println)
    if (source.isEmpty()) {
        println("No valid translation pairs were found.")
        return
    }

    NDManager.newBaseManager().use { manager ->
        val (dataset, vocabs) = NMT.buildDatasetNMT(text, 2, 8, 600, manager)
        println("Source vocabulary size: ${vocabs.first.length()}")
        val batches = dataset.getData(manager).iterator()
        if (batches.hasNext()) {
            batches.next().use { batch ->
                println(batch.data[0])
                println(batch.data[1])
                println(batch.labels[0])
                println(batch.labels[1])
            }
        }
    }
}

class MachineTranslation
