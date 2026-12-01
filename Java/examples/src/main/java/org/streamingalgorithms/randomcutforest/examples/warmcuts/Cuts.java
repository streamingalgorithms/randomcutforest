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

package org.streamingalgorithms.randomcutforest.examples.warmcuts;

import static org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts.*;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;

import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.Blades;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.Grid;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Snapshot.Harmonic;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.Clock;

/** One frame's cut: the relaxation, the clusters and their representatives. */
final class Cuts {
    int k; // clusters found
    int elbow; // modes before the largest ratio of relaxed cuts
    double jump;
    double[] mu;
    double[] degree;
    int[] label; // reference point -> cluster
    int[] color; // cluster -> palette index, stable across frames
    double ncutStart, ncut;
    double frustration; // with per-point scales, -(lowest eigenvalue of D^-1/2 W D^-1/2), or zero
    int sweeps;
    int perBlade; // labelled clusters: labels per blade, zero for the cut
    Snapshot.Collusive collusive; // of the cut's partition; null when not read
    int iterations; // labelled clusters: conjugate gradient iterations
    double accuracy; // labelled clusters: share of the free reference points coloured as their blade
    double[][][] reps; // cluster -> representatives
    double[][] repWeight; // cluster -> share of the cluster each stands for
    double[][] basis; // reference point -> eigenvector rows of D^-1/2 W D^-1/2, slowest first
    int dim; // eigenvectors in the spectral start
    int candidate; // modes before the largest ratio of relaxed cuts, even when it is too small to
                   // count as a gap
    int[] startLabel; // reference point -> cluster of the spectral start, before the descent
    int startK;

    String representativeCounts() {
        StringBuilder s = new StringBuilder("[");
        for (int c = 0; c < k; c++) {
            s.append(c == 0 ? "" : ",").append(reps[c].length);
        }
        return s.append("]").toString();
    }

    /**
     * A piece of a cluster: its points (as numbered in the frame's snapshot) and
     * their snapshot.
     */
    static final class Piece {
        final int[] members;
        final Snapshot sub;
        double[] degree; // within the piece
        int[] split; // the best two-way cut found, or null
        double splitNcut = Double.POSITIVE_INFINITY;

        Piece(Snapshot snap, int[] members) {
            this.members = members;
            this.sub = snap.restrict(members);
        }
    }

    /**
     * What one frame hands the next. The stream replaces most stored points within
     * a frame here (the decay window is about a third of a frame), so the hand-over
     * is spatial, not by identity: each reference point of the new frame starts
     * from the eigenvector row and colour of the nearest reference point of the
     * last one. That is the information CURE carries forward in its
     * representatives.
     */
    static final class Warm {
        private Grid last; // last frame's reference points
        private double[][] lastRow = new double[0][];
        private int[] lastColor = new int[0];
        private int[] nearest = new int[0]; // this frame's point -> nearest point of the last frame
        private final Map<Integer, Integer> count = new HashMap<>(); // colour -> representatives last frame

        Cuts solve(Snapshot snap) {
            return solve(snap, null);
        }

        /**
         * As above; carried, if given, says which point of the last frame each point is
         * (-1 for a new one), so the hand-over is by identity, not by nearness.
         */
        Cuts solve(Snapshot snap, int[] carried) {
            int n = snap.n;
            int m = Math.min(MODES, n);
            double[] degree = snap.degrees();
            double[] s = new double[n];
            for (int i = 0; i < n; i++) {
                s[i] = 1.0 / Math.sqrt(degree[i]);
            }

            // ---- start: the last frame's rows, carried to the nearest new point ----
            nearest = new int[n];
            Arrays.fill(nearest, -1);
            boolean warm = last != null && lastRow.length > 0 && lastRow[0].length == m;
            if (last != null) {
                for (int i = 0; i < n; i++) {
                    nearest[i] = (carried != null && carried[i] >= 0 && carried[i] < lastColor.length) ? carried[i]
                            : last.nearest(snap.point[i]);
                }
            }
            double[][] v = new double[n][m];
            Random random = new Random(17);
            for (int i = 0; i < n; i++) {
                if (warm && nearest[i] >= 0) {
                    System.arraycopy(lastRow[nearest[i]], 0, v[i], 0, m);
                } else {
                    for (int c = 0; c < m; c++) {
                        v[i][c] = random.nextGaussian();
                    }
                }
            }
            for (int i = 0; i < n; i++) {
                v[i][0] = Math.sqrt(degree[i]); // the exact leading eigenvector
            }
            int iterations = warm ? WARM_ITERATIONS : COLD_ITERATIONS;

            // ---- with per-point scales, how far A falls below zero; A + sigma I is then
            // iterated ----
            double sigma = (snap.rate == null) ? 0.0 : Math.max(0.0, -lowest(snap, s));
            snap.shift = sigma;

            // ---- subspace iteration on A = D^-1/2 W D^-1/2, then Rayleigh-Ritz ----
            double[][] z = new double[n][m];
            double[][] scaled = new double[n][m];
            orthonormalize(v);
            for (int it = 0; it < iterations; it++) {
                applyA(snap, s, v, scaled, z, m, sigma);
                orthonormalize(z);
                double[][] swap = v;
                v = z;
                z = swap;
            }
            applyA(snap, s, v, scaled, z, m, sigma);
            double[][] b = new double[m][m];
            for (int p = 0; p < m; p++) {
                for (int c = 0; c < m; c++) {
                    double sum = 0;
                    for (int i = 0; i < n; i++) {
                        sum += v[i][p] * z[i][c];
                    }
                    b[p][c] = sum;
                }
            }
            for (int p = 0; p < m; p++) {
                for (int c = p + 1; c < m; c++) {
                    double avg = 0.5 * (b[p][c] + b[c][p]);
                    b[p][c] = avg;
                    b[c][p] = avg;
                }
            }
            double[][] w = new double[m][m];
            double[] lambda = jacobi(b, w);
            Integer[] order = new Integer[m];
            for (int c = 0; c < m; c++) {
                order[c] = c;
            }
            Arrays.sort(order, (x, y) -> Double.compare(lambda[y], lambda[x]));
            double[] mu = new double[m];
            double[][] basis = new double[n][m];
            for (int c = 0; c < m; c++) {
                mu[c] = lambda[order[c]] - sigma;
                for (int i = 0; i < n; i++) {
                    double sum = 0;
                    for (int p = 0; p < m; p++) {
                        sum += v[i][p] * w[p][order[c]];
                    }
                    basis[i][c] = sum;
                }
            }

            // ---- the number of clusters, and the start ----
            Cuts cuts = new Cuts();
            cuts.frustration = sigma;
            cuts.mu = mu;
            cuts.degree = degree;
            double[] jump = new double[1];
            cuts.elbow = elbow(mu, K_MAX, MIN_JUMP, jump);
            cuts.candidate = elbow(mu, K_MAX, 0.0, null);
            cuts.jump = jump[0];
            int k = cuts.elbow;
            double[][] y = new double[n][Math.max(1, k)];
            for (int i = 0; i < n; i++) {
                double norm = 0;
                for (int c = 0; c < k; c++) {
                    norm += basis[i][c] * basis[i][c];
                }
                norm = Math.sqrt(Math.max(norm, 1e-300));
                for (int c = 0; c < k; c++) {
                    y[i][c] = basis[i][c] / norm;
                }
            }
            double[][] seeds = seedsFromLastFrame(snap, y, degree, k);
            int[] label = (k <= 1) ? new int[n] : kmeans(y, degree, k, seeds, 7L, 50);
            k = compact(label);
            cuts.basis = basis;
            cuts.dim = cuts.elbow;
            cuts.startLabel = label.clone();
            cuts.startK = k;

            // ---- descent on the exact normalized cut ----
            cuts.ncutStart = snap.ncut(label, k, degree);
            cuts.sweeps = snap.descend(label, k, degree, DESCENT_SWEEPS);
            k = compact(label);
            cuts.ncut = snap.ncut(label, k, degree);
            cuts.k = k;
            cuts.label = label;
            cuts.color = inheritColors(snap, degree, label, k);

            // ---- representatives: recursive two-way cuts of each cluster ----
            cuts.reps = new double[k][][];
            cuts.repWeight = new double[k][];
            Map<Integer, Integer> nextCount = new HashMap<>();
            for (int c = 0; c < k; c++) {
                List<Integer> list = new ArrayList<>();
                for (int j = 0; j < n; j++) {
                    if (label[j] == c) {
                        list.add(j);
                    }
                }
                int[] members = list.stream().mapToInt(Integer::intValue).toArray();
                Integer before = count.get(cuts.color[c]);
                List<Piece> pieces = pieces(snap, members, before == null ? 1 : before);
                nextCount.put(cuts.color[c], pieces.size());
                representatives(snap, pieces, members.length, c, cuts);
            }
            count.clear();
            count.putAll(nextCount);

            // ---- hand this frame to the next ----
            last = new Grid(snap.point, snap.h);
            lastRow = basis;
            lastColor = new int[n];
            for (int i = 0; i < n; i++) {
                lastColor[i] = cuts.color[label[i]];
            }
            return cuts;
        }

        /**
         * The colour last frame gave the point nearest to point i, or null on the first
         * frame.
         */
        private Integer lastColor(int i) {
            return (nearest[i] >= 0) ? lastColor[nearest[i]] : null;
        }

        /**
         * k-means seeds from last frame's clusters: the degree-weighted mean, in this
         * frame's embedding, of the points whose nearest old point had that colour,
         * heaviest first. Null on the first frame; missing seeds are drawn by
         * k-means++.
         */
        private double[][] seedsFromLastFrame(Snapshot snap, double[][] y, double[] weight, int k) {
            if (k <= 1) {
                return null;
            }
            Map<Integer, double[]> sum = new HashMap<>();
            Map<Integer, Double> mass = new HashMap<>();
            for (int i = 0; i < snap.n; i++) {
                Integer old = lastColor(i);
                if (old == null) {
                    continue;
                }
                double[] acc = sum.computeIfAbsent(old, key -> new double[y[0].length]);
                for (int e = 0; e < acc.length; e++) {
                    acc[e] += weight[i] * y[i][e];
                }
                mass.merge(old, weight[i], Double::sum);
            }
            if (mass.isEmpty()) {
                return null;
            }
            List<Integer> heaviest = new ArrayList<>(mass.keySet());
            heaviest.sort((a, b) -> Double.compare(mass.get(b), mass.get(a)));
            int found = Math.min(k, heaviest.size());
            double[][] seeds = new double[found][];
            for (int c = 0; c < found; c++) {
                double[] acc = sum.get(heaviest.get(c));
                double total = mass.get(heaviest.get(c));
                seeds[c] = new double[acc.length];
                for (int e = 0; e < acc.length; e++) {
                    seeds[c][e] = acc[e] / total;
                }
            }
            return seeds;
        }

        /**
         * Colours as a matching: each cluster takes the old colour that the last frame
         * gave most of its volume (through the nearest old points), heaviest pairs
         * first; a cluster left over takes the lowest colour nobody uses.
         */
        private int[] inheritColors(Snapshot snap, double[] weight, int[] label, int k) {
            Map<Long, Double> overlap = new HashMap<>();
            for (int i = 0; i < snap.n; i++) {
                Integer old = lastColor(i);
                if (old != null) {
                    overlap.merge(((long) label[i] << 32) | old, weight[i], Double::sum);
                }
            }
            List<Map.Entry<Long, Double>> pairs = new ArrayList<>(overlap.entrySet());
            pairs.sort((a, b) -> Double.compare(b.getValue(), a.getValue()));
            int[] color = new int[k];
            Arrays.fill(color, -1);
            Set<Integer> taken = new HashSet<>();
            for (Map.Entry<Long, Double> pair : pairs) {
                int c = (int) (pair.getKey() >>> 32);
                int old = (int) (pair.getKey() & 0xffffffffL);
                if (color[c] >= 0 || taken.contains(old)) {
                    continue;
                }
                color[c] = old;
                taken.add(old);
            }
            int next = 0;
            for (int c = 0; c < k; c++) {
                if (color[c] < 0) {
                    while (taken.contains(next)) {
                        next++;
                    }
                    color[c] = next;
                    taken.add(next);
                }
            }
            return color;
        }
    }

    /**
     * The Nystrom extension beside the cut: each frame the star's points are
     * assigned by the extended spectral start and by the descent rule, against the
     * same blades. On the reference points the Nystrom partition is the spectral
     * start, whose cut is the Ncut before the descent; every REPORT_EVERY frames
     * the reference points are also routed as if new, a check that the extension
     * reproduces the start.
     */
    static final class Nystrom {
        int frames, five, checks;
        double agreeAll, cutAgreeAll, agree, cutAgree, same, start, after, check;

        void add(Cuts cuts, int[] fanCut, int[] fanNystrom, int[] referenceNystrom, int[] truth) {
            frames++;
            double a = Blades.agreement(fanNystrom, cuts.startK, truth, BLADES);
            double b = Blades.agreement(fanCut, cuts.k, truth, BLADES);
            agreeAll += a;
            cutAgreeAll += b;
            if (cuts.k == BLADES && cuts.startK == BLADES) {
                five++;
                agree += a;
                cutAgree += b;
                start += cuts.ncutStart;
                after += cuts.ncut;
                int matched = 0;
                for (int x = 0; x < fanCut.length; x++) {
                    if (fanCut[x] == fanNystrom[x]) {
                        matched++;
                    }
                }
                same += (double) matched / Math.max(1, fanCut.length);
            }
            if (referenceNystrom != null && cuts.startK > 1) {
                int matched = 0;
                for (int i = 0; i < referenceNystrom.length; i++) {
                    if (referenceNystrom[i] == cuts.startLabel[i]) {
                        matched++;
                    }
                }
                checks++;
                check += (double) matched / Math.max(1, referenceNystrom.length);
            }
        }

        void print(Clock clock, int done) {
            if (frames == 0) {
                return;
            }
            System.out.printf(
                    "Nystrom extension of the spectral start: agreement with the blades over all frames %.4f "
                            + "(descent rule %.4f); %s per frame%n",
                    agreeAll / frames, cutAgreeAll / frames, clock.per(done));
            if (five > 0) {
                System.out.printf(
                        "  on the %d frames where start and cut both had %d clusters: agreement Nystrom %.4f, "
                                + "descent rule %.4f, same cluster for %.4f of the points; reference Ncut start %.4f, after descent %.4f%n",
                        five, BLADES, agree / five, cutAgree / five, same / five, start / five, after / five);
            }
            if (checks > 0) {
                System.out.printf(
                        "  reference points routed as new points kept their start cluster: %.4f (%d checks)%n",
                        check / checks, checks);
            }
        }
    }

    /**
     * Each coordinate's importance to the cut (Snapshot.coordinateResponse) and its
     * share of the affinity-weighted range, each normalized per frame, with their
     * means and spreads over the frames. Their ratio, importance per unit of range
     * share, is near one for every coordinate when the cut reads nothing, and
     * splits when some coordinates carry the partition: each frame the coordinates
     * are sorted by it, and those before the largest ratio between successive
     * values are selected when that ratio is at least MIN_JUMP, as the number of
     * clusters is read from the relaxed cuts; otherwise all are kept. Also the
     * second cut, solved on the same trees with the selected coordinates (or,
     * "linear", each weighted by its mean importance).
     */
    static final class Coordinates {
        final int dim;
        final double[] importance, importance2, share, ratio;
        final Map<String, Integer> selections = new TreeMap<>();
        int frames, again, againFive;
        double againAgree, againNystrom, againAgreeFive, againNystromFive, againK;

        Coordinates(int dim) {
            this.dim = dim;
            importance = new double[dim];
            importance2 = new double[dim];
            share = new double[dim];
            ratio = new double[dim];
        }

        void add(double[][] response) {
            if (response == null) {
                return;
            }
            double total = 0, totalShare = 0;
            for (int j = 0; j < dim; j++) {
                total += Math.abs(response[0][j]);
                totalShare += response[1][j];
            }
            if (total <= 0 || totalShare <= 0) {
                return;
            }
            frames++;
            double[] r = new double[dim];
            for (int j = 0; j < dim; j++) {
                double imp = response[0][j] / total, sh = response[1][j] / totalShare;
                importance[j] += imp;
                importance2[j] += imp * imp;
                share[j] += sh;
                r[j] = (sh > 0) ? imp / sh : 0.0;
                ratio[j] += r[j];
            }
            String key = Arrays.toString(select(r));
            selections.merge(key, 1, Integer::sum);
        }

        /**
         * The indices selected by the largest ratio between successive sorted values,
         * or all of them.
         */
        static int[] select(double[] r) {
            int d = r.length;
            Integer[] order = new Integer[d];
            for (int j = 0; j < d; j++) {
                order[j] = j;
            }
            Arrays.sort(order, (a, b) -> Double.compare(r[b], r[a]));
            int keep = d;
            double best = 0;
            for (int i = 1; i < d; i++) {
                double hi = r[order[i - 1]], lo = r[order[i]];
                double jump = (lo > 0) ? hi / lo : Double.POSITIVE_INFINITY;
                if (jump > best) {
                    best = jump;
                    keep = i;
                }
            }
            if (best < MIN_JUMP) {
                keep = d;
            }
            int[] out = new int[keep];
            for (int i = 0; i < keep; i++) {
                out[i] = order[i];
            }
            Arrays.sort(out);
            return out;
        }

        /**
         * The weights for the "select" second cut: one on the coordinates the mean
         * ratios select, zero elsewhere.
         */
        double[] selected() {
            double[] t = new double[dim];
            if (frames == 0) {
                Arrays.fill(t, 1.0);
                return t;
            }
            double[] mean = new double[dim];
            for (int j = 0; j < dim; j++) {
                mean[j] = ratio[j] / frames;
            }
            for (int j : select(mean)) {
                t[j] = 1.0;
            }
            return t;
        }

        /**
         * The weights for the "linear" second cut: mean importance so far, clipped at
         * zero, the largest one.
         */
        double[] theta() {
            double[] t = new double[dim];
            double largest = 0;
            for (int j = 0; j < dim; j++) {
                t[j] = Math.max(0.0, importance[j]);
                largest = Math.max(largest, t[j]);
            }
            for (int j = 0; j < dim; j++) {
                t[j] = (largest > 0) ? t[j] / largest : 1.0;
            }
            return t;
        }

        void addReweighted(int k, double agree, double nystromAgree) {
            again++;
            againK += k;
            againAgree += agree;
            againNystrom += nystromAgree;
            if (k == BLADES) {
                againFive++;
                againAgreeFive += agree;
                againNystromFive += nystromAgree;
            }
        }

        void print(Clock response, Clock reweight, int done) {
            if (frames == 0) {
                return;
            }
            StringBuilder imp = new StringBuilder(), spread = new StringBuilder(), sh = new StringBuilder(),
                    ra = new StringBuilder(), th = new StringBuilder();
            double[] t = "linear".equals(REWEIGHT) ? theta() : selected();
            for (int j = 0; j < dim; j++) {
                double m = importance[j] / frames;
                imp.append(String.format(" %6.3f", m));
                spread.append(String.format(" %6.3f", Math.sqrt(Math.max(0.0, importance2[j] / frames - m * m))));
                sh.append(String.format(" %6.3f", share[j] / frames));
                ra.append(String.format(" %6.2f", ratio[j] / frames));
                th.append(String.format(" %6.3f", t[j]));
            }
            System.out.printf("coordinates, averaged over %d frames (%s per frame):%n", frames, response.per(done));
            System.out.println("  importance to the cut   " + imp);
            System.out.println("    its spread over frames" + spread);
            System.out.println("  share of weighted range " + sh);
            System.out.println("  importance per share    " + ra);
            System.out.println("  selected each frame (coordinates: frames): " + selections);
            if (again > 0) {
                System.out.println("  weights of the second cut" + th + " (" + REWEIGHT + ")");
                System.out.printf(
                        "  second cut on the same trees (%s per frame): %.1f%% of %d frames with %d clusters, "
                                + "average %.2f; agreement with the blades %.4f (Nystrom %.4f), on its frames with %d clusters "
                                + "%.4f (Nystrom %.4f)%n",
                        reweight.per(done), 100.0 * againFive / again, again, BLADES, againK / again,
                        againAgree / again, againNystrom / again, BLADES,
                        againFive > 0 ? againAgreeFive / againFive : Double.NaN,
                        againFive > 0 ? againNystromFive / againFive : Double.NaN);
            }
        }
    }

    /**
     * The clusters shown with labels on: perBlade reference points of each blade
     * are labelled at random, and every reference point takes the colour of largest
     * harmonic value of W (conjugate gradients with the diagonal, products being
     * the passes of Snapshot.multiply, so any affinity serves). A fan point takes
     * the colour to whose reference points it has the largest affinity, routed as
     * in assign. The colours are matched to the cut's clusters for the palette, and
     * represented as the cut's clusters are.
     */
    static final class Labelled {
        Cuts cuts;
        int[] fan;

        static Labelled solve(Snapshot snap, Cuts cut, int[] truth, int perBlade, Random random, float[][] frame,
                double[] frameRate) {
            int n = snap.n;
            boolean[] fixed = new boolean[n];
            double[][] y = new double[n][BLADES];
            for (int b = 0; b < BLADES; b++) {
                List<Integer> of = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    if (truth[i] == b) {
                        of.add(i);
                    }
                }
                Collections.shuffle(of, random);
                for (int q = 0; q < Math.min(perBlade, of.size()); q++) {
                    fixed[of.get(q)] = true;
                    y[of.get(q)][b] = 1.0;
                }
            }
            double[][] colour = new double[n][BLADES];
            int iterations = new Harmonic(snap).consensus(fixed, y, cut.degree, BLADES, Harmonic.DIAGONAL, colour);
            int[] label = new int[n];
            int right = 0, free = 0;
            for (int i = 0; i < n; i++) {
                double[] c = fixed[i] ? y[i] : colour[i];
                for (int b = 1; b < BLADES; b++) {
                    if (c[b] > c[label[i]]) {
                        label[i] = b;
                    }
                }
                if (!fixed[i]) {
                    free++;
                    right += (label[i] == truth[i]) ? 1 : 0;
                }
            }
            int k = compact(label);
            Labelled out = new Labelled();
            Cuts c = new Cuts();
            c.k = k;
            c.label = label;
            c.degree = cut.degree;
            c.mu = cut.mu;
            c.elbow = cut.elbow;
            c.jump = cut.jump;
            c.frustration = cut.frustration;
            c.color = matchColors(label, k, cut.label, cut.color, cut.k);
            c.ncut = c.ncutStart = snap.ncut(label, k, cut.degree);
            c.perBlade = perBlade;
            c.iterations = iterations;
            c.accuracy = (free > 0) ? (double) right / free : 1.0;
            c.reps = new double[k][][];
            c.repWeight = new double[k][];
            for (int q = 0; q < k; q++) {
                List<Integer> list = new ArrayList<>();
                for (int j = 0; j < n; j++) {
                    if (label[j] == q) {
                        list.add(j);
                    }
                }
                int[] members = list.stream().mapToInt(Integer::intValue).toArray();
                representatives(snap, pieces(snap, members, 1), members.length, q, c);
            }
            out.cuts = c;
            double[] aff = (k > 1) ? snap.clusterAffinityOf(frame, frameRate, label, k) : null;
            out.fan = new int[frame.length];
            for (int x = 0; x < frame.length && aff != null; x++) {
                for (int q = 1; q < k; q++) {
                    if (aff[x * k + q] > aff[x * k + out.fan[x]]) {
                        out.fan[x] = q;
                    }
                }
            }
            return out;
        }

        /** Running totals over the frames on which labels were shown. */
        static final class Tally {
            int frames;
            double agreement, references, ncut, iterations;

            void add(Labelled l, double fanAgreement) {
                frames++;
                agreement += fanAgreement;
                references += l.cuts.accuracy;
                ncut += l.cuts.ncut;
                iterations += l.cuts.iterations;
            }

            void print() {
                if (frames > 0) {
                    System.out.printf(
                            "labels shown on %d frames: agreement with the blades %.4f, free reference points %.4f, Ncut %.4f, CG iterations %.1f%n",
                            frames, agreement / frames, references / frames, ncut / frames, iterations / frames);
                }
            }
        }
    }
}
