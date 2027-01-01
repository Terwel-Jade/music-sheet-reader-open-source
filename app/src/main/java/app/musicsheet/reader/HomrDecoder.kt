// SPDX-License-Identifier: AGPL-3.0-only
// This file contains a changed part of homr 1.0.0 (https://github.com/liebharc/homr): ScoreDecoder.generate, written again in
// Kotlin in 2026. It is licensed under AGPL-3.0 with homr's additional permission, see agpl-3.0.txt and homr-exception.md in
// src/main/assets/licenses. Keep other code of the app out of this file.

package app.musicsheet.reader

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** The loop of homr that writes one symbol after another. */
object HomrDecoder {
    private val environment: OrtEnvironment = OrtEnvironment.getEnvironment()

    /**
     * What the decoder wrote for a staff: for each step the tokens in the order of [TOKEN_OUTPUTS], and where on the
     * image it looked (x and y).
     */
    class Decoded(val tokens: IntArray, val attention: FloatArray)

    /**
     * Does the work of ScoreDecoder.generate in homr: each step gets the symbol of the step before and a cache, and
     * takes the most likely token of each kind, until the end of the staff.
     *
     * [start] prepares the image of the staff once and [step] writes one symbol. See docs/models.md.
     */
    @JvmStatic
    fun decode(
        start: OrtSession,
        step: OrtSession,
        context: ByteArray,
        contextShape: LongArray,
        maxLength: Int,
        endToken: Int,
    ): Decoded {
        val tokens = ArrayList<IntArray>()
        val attention = ArrayList<FloatArray>()
        val caches = step.inputNames.filter { it.startsWith("cache_in") }
        val outputs = step.outputNames
        val image = floats(context, contextShape).use { start.run(mapOf("context" to it)) }
        val fixed = image.associate { (name, value) -> name.replace("out", "in") to value as OnnxTensor }
        val empty = OnnxTensor.createTensor(environment, FloatBuffer.allocate(0), longArrayOf(1, CACHE_HEADS, 0, CACHE_WIDTH))
        var previous: OrtSession.Result? = null
        try {
            var last = intArrayOf(START_TOKEN, 0, 0, 0, 0, 0)
            for (index in 0 until maxLength) {
                val own = TOKEN_INPUTS.mapValues { (_, kind) -> number(last[kind], 2) } + ("cache_len" to number(index, 1))
                val written = caches.filter { it !in fixed }.associateWith { name ->
                    previous?.let { it.get(name.replace("in", "out")).get() as OnnxTensor } ?: empty
                }
                val result = step.run(own + fixed + written, outputs)
                own.values.forEach { it.close() }
                previous?.close()
                previous = result
                last = IntArray(TOKEN_OUTPUTS.size) { likeliest(result.get(TOKEN_OUTPUTS[it]).get() as OnnxTensor) }
                if (last[0] == endToken) break
                tokens += last
                val place = (result.get("attention").get() as OnnxTensor).floatBuffer
                attention += floatArrayOf(place.get(0), place.get(1))
            }
        } finally {
            previous?.close()
            image.close()
            empty.close()
        }
        return Decoded(tokens.flatMap { it.asList() }.toIntArray(), attention.flatMap { it.asList() }.toFloatArray())
    }

    private fun floats(data: ByteArray, shape: LongArray): OnnxTensor {
        val buffer = ByteBuffer.allocateDirect(data.size).order(ByteOrder.nativeOrder())
        buffer.put(data).rewind()
        return OnnxTensor.createTensor(environment, buffer.asFloatBuffer(), shape)
    }

    private fun number(value: Int, dimensions: Int) =
        OnnxTensor.createTensor(environment, LongBuffer.wrap(longArrayOf(value.toLong())), LongArray(dimensions) { 1 })

    private fun likeliest(scores: OnnxTensor): Int {
        val values = scores.floatBuffer
        var best = 0
        for (i in 1 until values.remaining()) if (values.get(i) > values.get(best)) best = i
        return best
    }

    private val TOKEN_OUTPUTS =
        listOf("out_rhythms", "out_pitchs", "out_lifts", "out_positions", "out_articulations", "out_slurs")

    /** The inputs of the decoder, and which of [TOKEN_OUTPUTS] each one repeats. */
    private val TOKEN_INPUTS = mapOf("rhythms" to 0, "pitchs" to 1, "lifts" to 2, "articulations" to 4, "slurs" to 5)
    private const val START_TOKEN = 1
    private const val CACHE_HEADS = 8L
    private const val CACHE_WIDTH = 64L
}
