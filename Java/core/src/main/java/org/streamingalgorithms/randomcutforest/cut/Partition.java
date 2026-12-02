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

package org.streamingalgorithms.randomcutforest.cut;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;

/**
 * A normalized cut of a kernel's reference points: their clusters, the cut's
 * value, and the spectral start it came from, by which any other point is
 * labelled through its routed row (the Nystr&ouml;m extension).
 */
public final class Partition {

    private final CutKernel kernel;
    private final int k;
    private final int[] label;
    private final double ncut;
    private final double[] degree;
    private final double[] mu; // the leading eigenvalues of D^-1/2 K D^-1/2
    private final double[][] basis; // their eigenvectors, one row per reference point
    private final int dim; // the modes the clusters were found in
    private final int sweeps;

    Partition(CutKernel kernel, int k, int[] label, double ncut, double[] degree, double[] mu, double[][] basis,
            int dim, int sweeps) {
        this.kernel = kernel;
        this.k = k;
        this.label = label;
        this.ncut = ncut;
        this.degree = degree;
        this.mu = mu;
        this.basis = basis;
        this.dim = dim;
        this.sweeps = sweeps;
    }

    /** The number of clusters. */
    public int clusters() {
        return k;
    }

    /** The cluster of each reference point, 0 to clusters() - 1. */
    public int[] labels() {
        return label.clone();
    }

    /** The k-way normalized cut, sum over clusters of cut / volume. */
    public double normalizedCut() {
        return ncut;
    }

    /** The degrees of the reference points. */
    public double[] degrees() {
        return degree.clone();
    }

    /**
     * The leading eigenvalues of D^-1/2 K D^-1/2, largest first; 1 - mu is the
     * relaxed normalized cut of a mode.
     */
    public double[] eigenvalues() {
        return mu.clone();
    }

    /**
     * The eigenvector rows of the spectral start, one per reference point, slowest
     * mode first; shared, not to be changed.
     */
    public double[][] embedding() {
        return basis;
    }

    /**
     * The modes the clusters were found in, and the Nystr&ouml;m extension uses.
     */
    public int modes() {
        return dim;
    }

    /** The descent's sweeps that moved a reference point. */
    public int sweeps() {
        return sweeps;
    }

    /** The kernel the partition is of. */
    public CutKernel kernel() {
        return kernel;
    }

    /**
     * The clusters of any points, by the Nystr&ouml;m extension of the spectral
     * start: a point's routed row against u_c / (sqrt(d) mu_c) gives its
     * coordinates in the first dim modes, and it takes the cluster whose
     * degree-weighted mean direction is nearest. A reference point gets back its
     * start row.
     */
    public int[] assign(float[][] points) {
        checkNotNull(points, "points must not be null");
        int[] out = new int[points.length];
        int n = label.length;
        if (k <= 1 || dim <= 1) {
            return out;
        }
        double[][] center = new double[k][dim];
        double[] weight = new double[k];
        for (int i = 0; i < n; i++) {
            double norm = norm(basis[i]);
            for (int c = 0; c < dim; c++) {
                center[label[i]][c] += degree[i] * basis[i][c] / norm;
            }
            weight[label[i]] += degree[i];
        }
        for (int e = 0; e < k; e++) {
            for (int c = 0; c < dim; c++) {
                center[e][c] /= Math.max(weight[e], 1e-300);
            }
        }
        double[][] w = new double[n][dim];
        for (int j = 0; j < n; j++) {
            double sd = Math.sqrt(degree[j]);
            for (int c = 0; c < dim; c++) {
                w[j][c] = (Math.abs(mu[c]) > 1e-12) ? basis[j][c] / (sd * mu[c]) : 0;
            }
        }
        double[][] row = new double[points.length][dim];
        kernel.rows(points, w, row, dim);
        for (int x = 0; x < points.length; x++) {
            double norm = norm(row[x]), best = Double.MAX_VALUE;
            for (int e = 0; e < k; e++) {
                double d2 = 0;
                for (int c = 0; c < dim; c++) {
                    double t = row[x][c] / norm - center[e][c];
                    d2 += t * t;
                }
                if (d2 < best) {
                    best = d2;
                    out[x] = e;
                }
            }
        }
        return out;
    }

    private double norm(double[] v) {
        double s = 0;
        for (int c = 0; c < dim; c++) {
            s += v[c] * v[c];
        }
        return Math.sqrt(Math.max(s, 1e-300));
    }
}
