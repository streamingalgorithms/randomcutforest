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

import static java.lang.Math.PI;
import static org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts.*;

import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.GridLayout;
import java.awt.RenderingHints;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.IntUnaryOperator;
import java.util.function.Supplier;

import javax.swing.BoxLayout;
import javax.swing.JComponent;
import javax.swing.JFrame;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;

import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.examples.plot.Board;
import org.streamingalgorithms.randomcutforest.examples.plot.Plot2D;
import org.streamingalgorithms.randomcutforest.returntypes.AnisotropicLocalGeometry;

/**
 * The window of the example: both panels, the cards of their boards, the
 * toggles and keys they share, and the geometry they draw (blades, grid).
 */
final class Display {
    private Display() {
    }

    /**
     * Both panels in one window. The keys are bound on the left panel only: two
     * panels of one window that both bind a key in WHEN_IN_FOCUSED_WINDOW would see
     * only one of them receive it.
     */
    static final class Pane {
        final Plot2D left;
        final Plot2D right;
        // the bottom row: the comparison of anomaly readings, the spectrum, the keys
        final Board[] boards = { new Board(), new Board(), new Board() };

        private Pane(double range) {
            left = Plot2D.offscreen(range);
            right = Plot2D.offscreen(range);
            right.getInputMap(JComponent.WHEN_IN_FOCUSED_WINDOW).clear();
        }

        static Pane offscreen(double range) {
            return new Pane(range);
        }

        static Pane open(String title, double range, int px) throws Exception {
            Pane pane = new Pane(range);
            SwingUtilities.invokeAndWait(() -> {
                JFrame frame = new JFrame(title);
                frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
                JPanel row = new JPanel(new GridLayout(1, 2, 2, 0));
                pane.left.setPreferredSize(new Dimension(px, px));
                pane.right.setPreferredSize(new Dimension(px, px));
                row.add(pane.left);
                row.add(pane.right);
                JPanel bottom = new JPanel();
                bottom.setLayout(new BoxLayout(bottom, BoxLayout.X_AXIS));
                int[] widths = boardWidths(px);
                for (int b = 0; b < pane.boards.length; b++) {
                    pane.boards[b].setPreferredSize(new Dimension(widths[b], boardHeight(px)));
                    bottom.add(pane.boards[b]);
                }
                frame.getContentPane().add(row, BorderLayout.CENTER);
                frame.getContentPane().add(bottom, BorderLayout.SOUTH);
                frame.pack();
                frame.setLocationRelativeTo(null);
                frame.setVisible(true);
            });
            return pane;
        }
    }

    /**
     * What both panels share: the fan's points, and the boxes the forest returns at
     * the reference points and at the flagged points. None of it depends on either
     * clustering.
     */
    static final class View {
        float[][] frame;
        final List<List<double[][]>> boxes = new ArrayList<>(); // GAP, CUT, PASSAGE, READING
        final List<Integer> owner = new ArrayList<>(); // reference point of each box
        final List<double[][]> anomalyBoxes = new ArrayList<>();

        static View of(RandomCutForest forest, float[][] frame, Snapshot snap, List<float[]> flagged,
                AnisotropicLocalGeometry[] known) {
            View view = new View();
            view.frame = frame;
            for (int kind = 0; kind < 4; kind++) {
                view.boxes.add(new ArrayList<>());
            }
            int stride = Math.max(1, (snap.n + BOX_POINTS - 1) / BOX_POINTS);
            for (int u = 0; u < snap.n; u += stride) {
                AnisotropicLocalGeometry geometry = (known != null) ? known[u]
                        : forest.getAnisotropicGeometry(snap.point[u]);
                if (geometry.isEmpty()) {
                    continue;
                }
                view.boxes.get(0).add(boxPolygon(snap.point[u], geometry.cut().gapOffsets()));
                view.boxes.get(1).add(boxPolygon(snap.point[u], geometry.cut().offsets()));
                view.boxes.get(2).add(boxPolygon(snap.point[u], geometry.passage().offsets()));
                view.boxes.get(3).add(boxPolygon(snap.point[u], geometry.reading().offsets()));
                view.owner.add(u);
            }
            for (float[] q : flagged) {
                AnisotropicLocalGeometry geometry = forest.getAnisotropicGeometry(q);
                if (!geometry.isEmpty()) {
                    view.anomalyBoxes.add(boxPolygon(q, geometry.cut().gapOffsets()));
                }
            }
            return view;
        }
    }

    static final class Blades {
        /**
         * Fan.getData draws the blade of point i as the i-th nextInt of new Random(0).
         */
        static int[] ofData(int size, int blades) {
            Random prg = new Random(0);
            int[] out = new int[size];
            for (int i = 0; i < size; i++) {
                out[i] = prg.nextInt(blades);
            }
            return out;
        }

        static int[] ofFrame(int[] blade, int size) {
            return Arrays.copyOf(blade, size);
        }

        /**
         * A stored point's blade, from its angle: blade b lies along -2 pi b / blades,
         * turned by the frame's rotation. Points stored a few frames ago have turned a
         * few degrees less, far from the 2 pi / blades between blades.
         */
        static int[] ofPoints(float[][] p, int degree, int blades) {
            int[] out = new int[p.length];
            for (int i = 0; i < p.length; i++) {
                double angle = Math.atan2(p[i][1], p[i][0]);
                double best = Double.MAX_VALUE;
                for (int b = 0; b < blades; b++) {
                    double axis = -2 * PI * b / blades + 2 * PI * degree / 360;
                    double gap = Math.abs(Math.IEEEremainder(angle - axis, 2 * PI));
                    if (gap < best) {
                        best = gap;
                        out[i] = b;
                    }
                }
            }
            return out;
        }

        /**
         * The share of points whose cluster is matched to their blade, matching
         * clusters to blades one to one by largest overlap first.
         */
        static double agreement(int[] label, int k, int[] truth, int blades) {
            long[][] overlap = new long[Math.max(k, 1)][blades];
            for (int i = 0; i < label.length; i++) {
                if (label[i] >= 0 && label[i] < k) {
                    overlap[label[i]][truth[i]]++;
                }
            }
            boolean[] usedCluster = new boolean[Math.max(k, 1)];
            boolean[] usedBlade = new boolean[blades];
            long matched = 0;
            for (int step = 0; step < Math.min(k, blades); step++) {
                long best = -1;
                int bc = -1, bb = -1;
                for (int c = 0; c < k; c++) {
                    for (int b = 0; b < blades; b++) {
                        if (!usedCluster[c] && !usedBlade[b] && overlap[c][b] > best) {
                            best = overlap[c][b];
                            bc = c;
                            bb = b;
                        }
                    }
                }
                usedCluster[bc] = true;
                usedBlade[bb] = true;
                matched += best;
            }
            return (double) matched / Math.max(1, label.length);
        }
    }

    /**
     * Nearest-point lookup on a square grid over the first two coordinates, the
     * distance taken over all of them.
     */
    static final class Grid {
        private final float[][] p;
        private final double cell;
        private final Map<Long, List<Integer>> bucket = new HashMap<>();

        Grid(float[][] points, double cell) {
            this.p = points;
            this.cell = Math.max(cell, 1e-9);
            for (int i = 0; i < points.length; i++) {
                bucket.computeIfAbsent(key(ix(points[i][0]), ix(points[i][1])), x -> new ArrayList<>()).add(i);
            }
        }

        private long ix(double x) {
            return (long) Math.floor(x / cell);
        }

        private static long key(long a, long b) {
            return (a << 32) ^ (b & 0xffffffffL);
        }

        /** Index of the nearest point, or -1 if there are none. */
        int nearest(float[] q) {
            if (p.length == 0) {
                return -1;
            }
            long cx = ix(q[0]), cy = ix(q[1]);
            int best = -1;
            double bestD = Double.MAX_VALUE;
            for (int ring = 0; ring < 100000; ring++) {
                if (best >= 0 && (ring - 1) * cell > Math.sqrt(bestD)) {
                    break;
                }
                for (long a = cx - ring; a <= cx + ring; a++) {
                    for (long b = cy - ring; b <= cy + ring; b++) {
                        if (Math.max(Math.abs(a - cx), Math.abs(b - cy)) != ring) {
                            continue;
                        }
                        List<Integer> in = bucket.get(key(a, b));
                        if (in == null) {
                            continue;
                        }
                        for (int i : in) {
                            double d = 0;
                            for (int j = 0; j < q.length; j++) {
                                double t = q[j] - p[i][j];
                                d += t * t;
                            }
                            if (d < bestD) {
                                bestD = d;
                                best = i;
                            }
                        }
                    }
                }
            }
            return best;
        }
    }

    /**
     * The relaxed normalized cuts 1 - mu of the modes after the trivial one, at the
     * bottom right of the left panel. Dark bars are the modes before the gap, one
     * per cluster after the first; the line is the gap.
     */
    /** The keys and their states, on their own board. */
    static final class KeysCard implements Board.Card {
        private final List<String[]> rows = new ArrayList<>();
        private final List<Supplier<String>> states = new ArrayList<>();

        KeysCard add(String key, String action, Supplier<String> state) {
            rows.add(new String[] { key, action });
            states.add(state);
            return this;
        }

        static Supplier<String> onOff(BooleanSupplier flag) {
            return () -> flag.getAsBoolean() ? "on" : "off";
        }

        @Override
        public void draw(Graphics2D g, int w, int h) {
            Graphics2D g2 = (Graphics2D) g.create();
            try {
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
                float size = Math.max(8.5f, Math.min(11f, (h - 16f) / (rows.size() + 0.5f) - 2f));
                Font plain = g2.getFont().deriveFont(Font.PLAIN, size), bold = plain.deriveFont(Font.BOLD);
                g2.setFont(plain);
                FontMetrics fm = g2.getFontMetrics();
                int keyW = 0, actionW = 0;
                for (String[] r : rows) {
                    keyW = Math.max(keyW, fm.stringWidth(r[0]));
                    actionW = Math.max(actionW, fm.stringWidth(r[1]));
                }
                int line = fm.getHeight(), x = 10, y = Math.max(8, (h - rows.size() * line) / 2);
                for (int i = 0; i < rows.size(); i++) {
                    int ty = y + i * line + fm.getAscent();
                    g2.setColor(INK);
                    g2.setFont(bold);
                    g2.drawString(rows.get(i)[0], x, ty);
                    g2.setFont(plain);
                    g2.drawString(rows.get(i)[1], x + keyW + 8, ty);
                    String state = (states.get(i) == null) ? "" : states.get(i).get();
                    g2.setColor(new Color(110, 110, 110));
                    g2.drawString(state, w - 10 - fm.stringWidth(state), ty);
                }
            } finally {
                g2.dispose();
            }
        }
    }

    static final class SpectrumCard implements Board.Card {
        private final double[] mu;
        private final int elbow;
        private final double jump, frustration;
        private final IntUnaryOperator bottom; // pixels left free at the bottom of a board h high
        private final boolean perPoint;
        private final BooleanSupplier shown;

        SpectrumCard(Cuts cuts, IntUnaryOperator bottom, boolean perPoint, BooleanSupplier shown) {
            this.mu = cuts.mu.clone();
            this.elbow = cuts.elbow;
            this.jump = cuts.jump;
            this.frustration = cuts.frustration;
            this.bottom = bottom;
            this.perPoint = perPoint;
            this.shown = shown;
        }

        @Override
        public void draw(Graphics2D g, int width, int height) {
            if (!shown.getAsBoolean()) {
                return;
            }
            Graphics2D g2 = (Graphics2D) g.create();
            try {
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                int x = 8, y = 8, w = width - 16, h = height - 16 - bottom.applyAsInt(height);
                g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 11f));
                FontMetrics fm = g2.getFontMetrics();
                g2.setColor(INK);
                String head = (elbow >= 2) ? String.format("%d clusters, gap x%.1f", elbow, jump)
                        : "no gap: one cluster";
                if (perPoint) {
                    head += String.format(", \u03c3 %.3f", frustration);
                }
                g2.drawString(head, x + 8, y + 4 + fm.getAscent());
                int x0 = x + 12, x1 = x + w - 10;
                int y0 = y + 10 + fm.getHeight(), y1 = y + h - 8;
                int bars = mu.length - 1;
                double top = 1e-12;
                for (int i = 1; i <= bars; i++) {
                    top = Math.max(top, relaxed(mu[i]));
                }
                double slot = (double) (x1 - x0) / Math.max(1, bars);
                for (int i = 1; i <= bars; i++) {
                    double v = relaxed(mu[i]) / top;
                    int bx = (int) Math.round(x0 + (i - 1) * slot + 0.17 * slot);
                    int bw = Math.max(2, (int) Math.round(0.66 * slot));
                    int by = (int) Math.round(y1 - v * (y1 - y0));
                    g2.setColor(i < elbow ? INK : new Color(170, 170, 170));
                    g2.fillRect(bx, by, bw, Math.max(1, y1 - by));
                }
                if (elbow >= 2) {
                    int ex = (int) Math.round(x0 + (elbow - 1) * slot);
                    g2.setStroke(new BasicStroke(1f));
                    g2.setColor(INK);
                    g2.drawLine(ex, y0 - 2, ex, y1);
                }
            } finally {
                g2.dispose();
            }
        }
    }

    /** The toggles, shared by both panels. */
    static final class Toggles {
        final AtomicBoolean data = new AtomicBoolean(true);
        final AtomicBoolean lines = new AtomicBoolean(true);
        final AtomicBoolean anomaly = new AtomicBoolean(true);
        final AtomicBoolean reps = new AtomicBoolean(true);
        final AtomicBoolean spectrum = new AtomicBoolean(true);
        final AtomicBoolean matrix = new AtomicBoolean(true);
        final AtomicInteger boxes = new AtomicInteger(0); // index into BOXES, or -1 for none
        final AtomicInteger affinity = new AtomicInteger(Math.max(0, AFFINITY)); // index into AFFINITIES
        final AtomicBoolean labels = new AtomicBoolean(LABELS_SHOWN); // harmonic colours instead of the cut
        final AtomicBoolean slow = new AtomicBoolean(SLOW_REFERENCES); // the reference set kept across frames
        final AtomicBoolean collusive = new AtomicBoolean(COLLUSIVE_SHOWN); // the collusive cut on the left
    }
}
