/*
 * Copyright 2026 The streamingalgorithms authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * A copy of the License is located at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or in the "license" file accompanying this file. This file is distributed
 * on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
 * express or implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

package org.streamingalgorithms.randomcutforest.store;

import static java.lang.Math.max;
import static java.lang.Math.min;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;

import java.util.Arrays;

import org.streamingalgorithms.randomcutforest.tree.Column;
import org.streamingalgorithms.randomcutforest.tree.VectorSupport;

/**
 * A point store whose stored shingles are contexts: each keeps, in place, the
 * next {@code horizon} blocks of the stream that followed it, and every stored
 * block keeps one byte with the score energy of the shingle that ended at it.
 * The trees see an ordinary {@link PointStore}; nothing in PointStore changes.
 *
 * <p>
 * With internal shingling and no rotation, consecutive shingles overlap, and
 * the blocks written after a shingle are its continuation. A PointStore
 * compacts each live point to its own dimensions values, which drops a
 * continuation once the later shingles are no longer stored. This store keeps
 * it true at all times, with two changes to compaction:
 * <ul>
 * <li>each live point keeps the span [location, location + dimensions + horizon
 * * baseDimension), cut at the end of the written values; and</li>
 * <li>the newest dimensions values are always kept, so every new shingle is
 * written as one new block right after the last.</li>
 * </ul>
 * An immature context's span reaches the end of the written values, so its
 * continuation keeps growing in place; the kept newest values only spare a
 * restart (a full shingle written again, recorded as a break) when the newest
 * shingles are not sampled. Contiguous runs share their spans, so the extra
 * memory is at most horizon blocks per run of live points, not per point. A
 * context is mature when all horizon blocks of its continuation have arrived;
 * that is read off its location, with no state of its own.
 *
 * <p>
 * One byte per block: bit 7 marks a block that does not continue the block
 * before it (the first shingle, or the first block written after an update that
 * advanced the shingle without storing it, see
 * {@link #add(float[], long, boolean)}); bits 0 to 6 hold the score energy
 * max(0, score - 1) of the shingle that ended at the block, in steps of
 * {@link #ENERGY_STEP}, saturating at {@link #MAX_ENERGY} (exp(-7.9) is below
 * 4e-4). A continuation stops at a marked block.
 *
 * <p>
 * Duplicates: a tree that meets a point equal to one of its leaves keeps the
 * leaf's (older) index, so every duplicate copy reads the continuation and the
 * energies of the oldest copy, the one that matures first. The newer copy's own
 * continuation is not kept.
 *
 * <p>
 * The hot path allocates nothing: compaction sorts into one scratch array that
 * grows only with the index capacity. There is no state mapper yet; the store
 * is built empty.
 */
public class ContextStore extends PointStore implements IContextStoreView {

    /** the resolution of a stored score energy */
    public static final double ENERGY_STEP = 1.0 / 16;
    /** bit 7 of a block's byte: the block does not continue the one before it */
    public static final int RUN_START = 0x80;
    /** bits 0 to 6 of a block's byte: the energy in steps of ENERGY_STEP */
    public static final int ENERGY_MASK = 0x7F;
    /** the largest stored energy */
    public static final double MAX_ENERGY = ENERGY_MASK * ENERGY_STEP;

    // the marker of the kept newest values in the compaction scratch
    private static final int PINNED = -1;

    protected final int horizon;
    // horizon * baseDimension, the values of one continuation
    protected final int tail;
    // the largest store, in points of dimensions values
    protected final int maxStorePoints;
    // one byte per block of the store
    protected byte[] blockByte;
    // set by an update that advanced the shingle without storing it
    protected boolean pendingBreak = false;

    // per index, the input count at which the point was stored: the time of its
    // last block, so that step k of its continuation arrived at sequence + k + 1
    protected long[] sequence = new long[0];

    private long[] scratch = new long[0];
    private final float[] peek;

    /**
     * The largest store, in points: every live point apart from the others with its
     * continuation, the kept newest shingle, and room for one more shingle.
     */
    public static int maxStorePoints(int capacity, int shingleSize, int horizon) {
        long blocks = (long) capacity * (shingleSize + horizon) + 2L * shingleSize;
        long points = (blocks + shingleSize - 1) / shingleSize;
        checkArgument(points * shingleSize < Integer.MAX_VALUE, "the store is too large");
        return (int) points;
    }

    /**
     * The largest stored location quotient (location / baseDimension), the bound of
     * the location column.
     */
    public static long locationBound(int capacity, int shingleSize, int horizon) {
        return (long) maxStorePoints(capacity, shingleSize, horizon) * shingleSize - 1;
    }

    protected ContextStore(Builder builder) {
        super(prepare(builder));
        this.horizon = builder.horizon;
        this.tail = horizon * baseDimension;
        this.maxStorePoints = maxStorePoints(capacity, shingleSize, horizon);
        checkArgument((long) maxStorePoints * dimensions < Integer.MAX_VALUE, "the store is too large");
        this.blockByte = new byte[currentStoreCapacity * shingleSize];
        this.peek = new float[dimensions];
    }

    /**
     * Fills the builder as an empty state, so that PointStore takes the location
     * column sized for the longer spans (PointStore's own bound would be too small)
     * and nothing in PointStore needs to change.
     */
    private static Builder prepare(Builder b) {
        checkArgument(b.internalShinglingEnabled, "a context store shingles internally");
        checkArgument(!b.internalRotationEnabled, "a context store does not rotate its shingles");
        checkArgument(b.horizon >= 1, "the horizon must be at least 1");
        checkArgument(b.dimensions > 0 && b.capacity > 0, "dimensions and capacity must be positive");
        checkArgument(b.shingleSize >= 1 && b.dimensions % b.shingleSize == 0, "incorrect use of shingle size");
        checkArgument(
                b.store == null && b.refCountBytes == null && b.refCount == null && b.location == null
                        && b.locationList == null && b.knownShingle == null && b.overflow == null,
                "a context store has no state mapper yet and is built empty");
        int size = (int) b.initialPointStoreSize.orElse(b.capacity);
        checkArgument(size > 0 && size <= b.capacity, "the initial size must be in 1 to capacity");
        b.currentStoreCapacity = size;
        b.indexCapacity = size;
        b.refCountBytes = new byte[size];
        b.location = Column.of(size, locationBound(b.capacity, b.shingleSize, b.horizon), true);
        b.startOfFreeSegment = 0;
        b.nextTimeStamp = 0;
        return b;
    }

    @Override
    public int getHorizon() {
        return horizon;
    }

    @Override
    public int getBaseDimension() {
        return baseDimension;
    }

    /**
     * Adds one block of the stream, as PointStore does, and records whether the new
     * shingle continues the stored stream. With updateShingleOnly the shingle
     * advances without being stored; the stored continuations then stop at the next
     * stored block.
     */
    @Override
    public Integer add(float[] point, long sequenceNum, boolean updateShingleOnly) {
        checkArgument(point != null && point.length == baseDimension, "a context store takes one block at a time");
        boolean writes = !updateShingleOnly && nextSequenceIndex + 1 >= shingleSize;
        boolean aligned = false;
        if (writes) {
            // the shingle this add will write, without advancing anything
            transformToShingledPoint(point, peek);
            // PointStore writes one block when the stored values end with the
            // shingle's first dimensions - baseDimension values; compaction keeps
            // the newest values, so the answer is the same after it
            aligned = startOfFreeSegment > 0 && checkShingleAlignment(startOfFreeSegment, peek);
        }
        Integer index = super.add(point, sequenceNum, updateShingleOnly);
        if (index != INFEASIBLE_POINTSTORE_INDEX) {
            if (sequence.length < locationListLength()) {
                sequence = Arrays.copyOf(sequence, locationListLength()); // grows with the index capacity
            }
            sequence[index] = nextSequenceIndex - 1;
        }
        if (!writes) {
            if (updateShingleOnly && startOfFreeSegment > 0) {
                pendingBreak = true;
            }
            return index;
        }
        int amount = aligned ? baseDimension : dimensions;
        int first = (startOfFreeSegment - amount) / baseDimension;
        int end = startOfFreeSegment / baseDimension;
        for (int b = first; b < end; b++) {
            blockByte[b] = 0;
        }
        if (!aligned || pendingBreak) {
            blockByte[first] = (byte) RUN_START;
        }
        pendingBreak = false;
        return index;
    }

    /**
     * Records the score the forest gave the newest stored shingle, as the energy of
     * the block that ends it. Call it after the add of that shingle.
     *
     * @param score the RCF score of the newest shingle
     */
    public void setNewestScore(double score) {
        checkState(startOfFreeSegment > 0, "no shingle is stored yet");
        int b = startOfFreeSegment / baseDimension - 1;
        blockByte[b] = (byte) ((blockByte[b] & RUN_START) | encodeEnergy(score));
    }

    /** the stored code of the energy max(0, score - 1) */
    public static int encodeEnergy(double score) {
        double e = score - 1;
        if (!(e > 0)) {
            return 0; // also for NaN
        }
        long q = Math.round(e / ENERGY_STEP);
        return (int) min(q, ENERGY_MASK);
    }

    /** the energy of a stored code */
    public static double decodeEnergy(int code) {
        return (code & ENERGY_MASK) * ENERGY_STEP;
    }

    /** Whether the index holds a stored point; never throws. */
    public boolean isLive(int index) {
        return index >= 0 && index < locationListLength() && isFeasible(index);
    }

    @Override
    public long getSequence(int index) {
        checkFeasible(index);
        return sequence[index];
    }

    @Override
    public int availableSteps(int index) {
        checkFeasible(index);
        int start = getLocation(index) + dimensions;
        int steps = min(horizon, (startOfFreeSegment - start) / baseDimension);
        int b = start / baseDimension;
        for (int k = 0; k < steps; k++) {
            if ((blockByte[b + k] & RUN_START) != 0) {
                return k;
            }
        }
        return max(steps, 0);
    }

    @Override
    public float continuationAt(int index, int step, int coord) {
        checkFeasible(index);
        checkArgument(step >= 0 && step < horizon && coord >= 0 && coord < baseDimension, "incorrect step or coord");
        int at = getLocation(index) + dimensions + step * baseDimension;
        checkArgument(at + baseDimension <= startOfFreeSegment, "that step has not arrived");
        checkArgument(step < availableSteps(index), "the stream broke before that step");
        return store[at + coord];
    }

    @Override
    public void getContinuationInto(int index, int steps, float[] answer, int offset) {
        checkArgument(steps >= 0 && steps <= availableSteps(index), "those steps are not available");
        checkArgument(answer != null && offset >= 0 && offset + steps * baseDimension <= answer.length,
                "incorrect array for 0-alloc");
        System.arraycopy(store, getLocation(index) + dimensions, answer, offset, steps * baseDimension);
    }

    @Override
    public double markEnergy(int index, int step) {
        checkFeasible(index);
        checkArgument(step >= 0 && step < horizon, "incorrect step");
        int at = getLocation(index) + dimensions + step * baseDimension;
        checkArgument(at + baseDimension <= startOfFreeSegment, "that step has not arrived");
        checkArgument(step < availableSteps(index), "the stream broke before that step");
        return decodeEnergy(blockByte[at / baseDimension]);
    }

    @Override
    public double markEnergySum(int index, int steps) {
        checkArgument(steps >= 0 && steps <= availableSteps(index), "those steps are not available");
        return sumMarkEnergy(index, steps);
    }

    private double sumMarkEnergy(int index, int steps) {
        int firstBlock = (getLocation(index) + dimensions) / baseDimension;
        double sum = 0;
        for (int step = 0; step < steps; step++) {
            sum += decodeEnergy(blockByte[firstBlock + step]);
        }
        return sum;
    }

    /**
     * Whether the index holds a stored point with every step of its continuation.
     */
    public boolean hasContinuation(int index) {
        return isLive(index) && availableSteps(index) == horizon;
    }

    /**
     * The L1 and squared Euclidean distances on the shingle from the query to each
     * of the first count points, read in place by VectorSupport's kernels
     * (L1distance and L2squared at offsets); either array may be null.
     */
    public void distancesInto(float[] query, int[] indices, int count, double[] l1, double[] l2squared) {
        checkArgument(query != null && query.length == dimensions, "incorrect query");
        for (int k = 0; k < count; k++) {
            checkFeasible(indices[k]);
            int at = getLocation(indices[k]);
            if (l1 != null) {
                l1[k] = VectorSupport.L1distance(query, 0, store, at, dimensions);
            }
            if (l2squared != null) {
                l2squared[k] = VectorSupport.L2squared(query, 0, store, at, dimensions);
            }
        }
    }

    /**
     * For each of the first count points, markEnergySum of its first steps marks,
     * in the same order. All requested steps must be available without a stream
     * break before the output array is written.
     */
    public void markEnergySumsInto(int[] indices, int count, int steps, double[] out) {
        checkArgument(steps >= 0 && steps <= horizon, "incorrect steps");
        checkArgument(count >= 0 && count <= indices.length && count <= out.length, "incorrect count");
        checkContinuations(indices, count, steps);
        for (int k = 0; k < count; k++) {
            out[k] = sumMarkEnergy(indices[k], steps);
        }
    }

    /**
     * The weighted sums of the continuations of the first count points over their
     * first steps blocks, read in place: adds weight * y and weight * y * y, mark
     * by mark, into first and second, and returns the sum of the weights. All
     * requested steps must be available without a stream break before either output
     * array is written.
     */
    public double weightedSums(int[] indices, double[] weights, int count, int steps, double[] first, double[] second) {
        checkArgument(steps >= 0 && steps <= horizon, "incorrect steps");
        checkArgument(count >= 0 && count <= indices.length && count <= weights.length, "incorrect count");
        int length = steps * baseDimension;
        checkArgument(first.length >= length && second.length >= length, "incorrect arrays for 0-alloc");
        checkContinuations(indices, count, steps);
        double total = 0;
        for (int k = 0; k < count; k++) {
            int at = getLocation(indices[k]) + dimensions;
            double w = weights[k];
            total += w;
            for (int j = 0; j < length; j++) {
                double y = store[at + j];
                double wy = w * y;
                first[j] += wy;
                second[j] += wy * y;
            }
        }
        return total;
    }

    private void checkContinuations(int[] indices, int count, int steps) {
        for (int k = 0; k < count; k++) {
            checkArgument(steps <= availableSteps(indices[k]), "those steps are not available");
        }
    }

    /**
     * Compaction that keeps continuations: each live point keeps its span with the
     * continuation, cut at the end of the written values, and the newest dimensions
     * values are kept. Spans that meet are moved together, so a continuation that
     * was contiguous stays contiguous; the block bytes move with the values.
     */
    @Override
    public void compact() {
        int len = locationListLength();
        if (scratch.length < len + 1) {
            scratch = new long[len + 1];
        }
        int n = 0;
        for (int i = 0; i < len; i++) {
            if (isFeasible(i)) {
                scratch[n++] = ((long) getLocation(i) << 32) | (i & 0xFFFFFFFFL);
            }
        }
        if (startOfFreeSegment > 0) {
            scratch[n++] = ((long) max(0, startOfFreeSegment - dimensions) << 32) | (PINNED & 0xFFFFFFFFL);
        }
        // in place; the JDK sort may allocate a run buffer for nearly sorted input,
        // and compaction is rare
        Arrays.sort(scratch, 0, n);

        int fresh = 0;
        int j = 0;
        while (j < n) {
            int blockStart = (int) (scratch[j] >>> 32);
            int blockEnd = spanEnd(scratch[j]);
            int k = j + 1;
            while (k < n && (int) (scratch[k] >>> 32) <= blockEnd) {
                blockEnd = max(blockEnd, spanEnd(scratch[k]));
                k++;
            }
            int shift = blockStart - fresh;
            for (int m = j; m < k; m++) {
                int idx = (int) scratch[m];
                if (idx != PINNED) {
                    setLocation(idx, (int) (scratch[m] >>> 32) - shift);
                }
            }
            int length = blockEnd - blockStart;
            if (shift > 0) {
                System.arraycopy(store, blockStart, store, fresh, length);
                System.arraycopy(blockByte, blockStart / baseDimension, blockByte, fresh / baseDimension,
                        length / baseDimension);
            }
            fresh += length;
            j = k;
        }
        startOfFreeSegment = fresh;
    }

    // the end of the span a compaction keeps for one entry, in the old positions
    private int spanEnd(long entry) {
        if ((int) entry == PINNED) {
            return startOfFreeSegment;
        }
        int start = (int) (entry >>> 32);
        return min(start + dimensions + tail, startOfFreeSegment);
    }

    @Override
    void resizeStore() {
        int newCapacity = (int) Math.floor(min(1.1 * currentStoreCapacity + 1, maxStorePoints));
        if (newCapacity > currentStoreCapacity) {
            store = Arrays.copyOf(store, newCapacity * dimensions);
            blockByte = Arrays.copyOf(blockByte, newCapacity * shingleSize);
            currentStoreCapacity = newCapacity;
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    public static class Builder extends PointStore.Builder<Builder> {

        protected int horizon = 1;

        public Builder() {
            internalShinglingEnabled = true;
        }

        // the steps of continuation each context keeps
        public Builder horizon(int horizon) {
            this.horizon = horizon;
            return this;
        }

        @Override
        public ContextStore build() {
            return new ContextStore(this);
        }
    }
}
