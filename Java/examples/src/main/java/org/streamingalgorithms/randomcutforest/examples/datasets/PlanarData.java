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

package org.streamingalgorithms.randomcutforest.examples.datasets;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * A labelled dataset in the plane, for the examples that turn a dataset in
 * front of a forest (NearNeighborExample, WarmCuts). Named by a spec:
 * <ul>
 * <li>{@code fan} or {@code fan:B}: {@link Fan} with B blades (5), labelled by
 * blade, as drawn;</li>
 * <li>{@code yinyang}: {@link Yinyang}, labelled by its three parts;</li>
 * <li>{@code clusters:K}: K Gaussian clusters on a circle, of spreads from one
 * to three, labelled by cluster (K = 4);</li>
 * <li>{@code csv:path}: a file of lines x,y or x,y,label (a first line that is
 * not numbers is a header; without labels every point is labelled 0).</li>
 * </ul>
 * A fan and the yin-yang keep their own coordinates; the others are centred at
 * their mean and scaled so that the farthest point lies at the radius asked
 * for, since the examples turn the data about the origin.
 */
public final class PlanarData {

    public final String name;
    public final float[][] points;
    public final int[] labels;
    public final int classes;
    // blades of a fan, 0 for any other dataset
    public final int blades;

    private PlanarData(String name, float[][] points, int[] labels, int blades) {
        this.name = name;
        this.points = points;
        this.labels = labels;
        this.blades = blades;
        int max = 0;
        for (int label : labels) {
            checkArgument(label >= 0, "labels are 0 or more");
            max = Math.max(max, label);
        }
        this.classes = max + 1;
    }

    /** True for a fan, whose blades the examples can read geometrically. */
    public boolean isFan() {
        return blades > 0;
    }

    /**
     * The dataset of a spec.
     *
     * @param spec   fan, fan:B, yinyang, clusters:K or csv:path
     * @param size   points to draw (a file gives its own)
     * @param seed   seed of the draw; for the yin-yang 0 draws unseeded, as
     *               {@link Yinyang#generate(int)} does
     * @param radius the radius a dataset without its own coordinates is scaled to
     * @return the dataset
     */
    public static PlanarData of(String spec, int size, int seed, double radius) {
        String[] p = spec.trim().split(":", 2);
        try {
            switch (p[0]) {
            case "fan":
                return fan(size, seed, (p.length > 1) ? Integer.parseInt(p[1]) : 5);
            case "yinyang":
                int[] parts = new int[size];
                float[][] yinyang = Yinyang.generate(size, (seed == 0) ? new Random() : new Random(seed), parts);
                return new PlanarData("yinyang", yinyang, parts, 0);
            case "clusters":
                return clusters(size, seed, (p.length > 1) ? Integer.parseInt(p[1]) : 4, radius);
            case "csv":
                checkArgument(p.length > 1, "csv:path");
                return csv(p[1], radius);
            default:
                throw new IllegalArgumentException(
                        "no dataset " + spec + ": fan, fan:B, yinyang, clusters:K or csv:path");
            }
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("dataset " + spec + " is malformed");
        }
    }

    /** A fan of the given blades, labelled by blade as {@link Fan} draws them. */
    public static PlanarData fan(int size, int seed, int blades) {
        checkArgument(blades > 0, "a fan has blades");
        float[][] points = Fan.getData(size, seed, blades);
        // Fan.getData draws the blade of point i as the i-th nextInt of new Random(0)
        Random prg = new Random(0);
        int[] labels = new int[size];
        for (int i = 0; i < size; i++) {
            labels[i] = prg.nextInt(blades);
        }
        return new PlanarData("fan:" + blades, points, labels, blades);
    }

    /** k Gaussian clusters with centres on a circle, scaled to the radius. */
    public static PlanarData clusters(int size, int seed, int k, double radius) {
        checkArgument(k > 0, "at least one cluster");
        Random prg = new Random(seed);
        float[][] points = new float[size][2];
        int[] labels = new int[size];
        for (int i = 0; i < size; i++) {
            int c = prg.nextInt(k);
            double angle = 2 * Math.PI * c / k;
            double spread = 1 + 2.0 * c / Math.max(1, k - 1);
            points[i][0] = (float) (10 * Math.cos(angle) + spread * prg.nextGaussian());
            points[i][1] = (float) (10 * Math.sin(angle) + spread * prg.nextGaussian());
            labels[i] = c;
        }
        return new PlanarData("clusters:" + k, scaled(points, radius), labels, 0);
    }

    /** Points x,y or x,y,label from a file, scaled to the radius. */
    public static PlanarData csv(String path, double radius) {
        List<String> lines;
        try {
            lines = Files.readAllLines(Paths.get(path));
        } catch (IOException e) {
            throw new IllegalArgumentException("cannot read " + path, e);
        }
        List<float[]> points = new ArrayList<>();
        List<Integer> labels = new ArrayList<>();
        for (int n = 0; n < lines.size(); n++) {
            String line = lines.get(n).trim();
            if (line.isEmpty()) {
                continue;
            }
            String[] f = line.split("\\s*,\\s*");
            checkArgument(f.length >= 2, path + " line " + (n + 1) + ": x,y or x,y,label");
            try {
                points.add(new float[] { Float.parseFloat(f[0]), Float.parseFloat(f[1]) });
                labels.add((f.length > 2) ? (int) Double.parseDouble(f[2]) : 0);
            } catch (NumberFormatException e) {
                checkArgument(n == 0, path + " line " + (n + 1) + " is not numbers");
            }
        }
        checkArgument(!points.isEmpty(), path + " has no points");
        int[] l = labels.stream().mapToInt(Integer::intValue).toArray();
        return new PlanarData(path, scaled(points.toArray(new float[0][]), radius), l, 0);
    }

    // the points centred at their mean, the farthest at the radius
    static float[][] scaled(float[][] points, double radius) {
        double mx = 0, my = 0;
        for (float[] p : points) {
            mx += p[0] / (double) points.length;
            my += p[1] / (double) points.length;
        }
        double far = 0;
        for (float[] p : points) {
            far = Math.max(far, Math.hypot(p[0] - mx, p[1] - my));
        }
        double s = (far > 0) ? radius / far : 1;
        float[][] out = new float[points.length][2];
        for (int i = 0; i < points.length; i++) {
            out[i][0] = (float) ((points[i][0] - mx) * s);
            out[i][1] = (float) ((points[i][1] - my) * s);
        }
        return out;
    }

    /**
     * The label of each point, as that of the nearest point of the frame in its
     * first two coordinates; frame[i] carries labels[i]. For points that have moved
     * little since they were drawn, as the stored points of a turning dataset.
     */
    public static int[] nearestLabels(float[][] points, float[][] frame, int[] labels) {
        int[] out = new int[points.length];
        for (int j = 0; j < points.length; j++) {
            double best = Double.MAX_VALUE;
            for (int i = 0; i < frame.length; i++) {
                double dx = points[j][0] - frame[i][0], dy = points[j][1] - frame[i][1];
                double d = dx * dx + dy * dy;
                if (d < best) {
                    best = d;
                    out[j] = labels[i];
                }
            }
        }
        return out;
    }
}
