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
import static java.lang.Math.cos;
import static java.lang.Math.sin;
import static org.streamingalgorithms.randomcutforest.examples.datasets.Fan.rotateClockWise;
import static org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts.*;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.GraphicsEnvironment;
import java.awt.event.KeyEvent;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.IntFunction;

import javax.imageio.ImageIO;
import javax.swing.JComponent;

import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.examples.Example;
import org.streamingalgorithms.randomcutforest.examples.LocalGeometryReaders;
import org.streamingalgorithms.randomcutforest.examples.datasets.PlanarData;
import org.streamingalgorithms.randomcutforest.examples.plot.Board;
import org.streamingalgorithms.randomcutforest.examples.plot.BoxUnionLayer;
import org.streamingalgorithms.randomcutforest.examples.plot.CutIsolines;
import org.streamingalgorithms.randomcutforest.examples.plot.GifWriter;
import org.streamingalgorithms.randomcutforest.examples.plot.Layer;
import org.streamingalgorithms.randomcutforest.examples.plot.Layers;
import org.streamingalgorithms.randomcutforest.examples.plot.Plot2D;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Cuts.Coordinates;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Cuts.Nystrom;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Cuts.Piece;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Cuts.Warm;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.Blades;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.KeysCard;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.Pane;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.SpectrumCard;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.Toggles;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.View;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.Clock;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.CollusiveTally;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.Disagreements;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.ReferenceTally;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.Score;
import org.streamingalgorithms.randomcutforest.parkservices.threshold.BasicThresholder;
import org.streamingalgorithms.randomcutforest.store.PointStore;
import org.streamingalgorithms.randomcutforest.summarization.ICluster;
import org.streamingalgorithms.randomcutforest.summarization.Summarizer;
import org.streamingalgorithms.randomcutforest.tree.VectorSupport;
import org.streamingalgorithms.randomcutforest.util.Weighted;

/**
 * Forest normalized cuts of the rotating fan, side by side with the CURE
 * summarizer on the same forest, in one window. Another dataset turns instead
 * with -Dwarmcuts.data (yinyang, clusters:K, csv:path, fan:B; see
 * {@link PlanarData#of}); its labels are the truth the cuts are scored against,
 * and the face diagnostics, which read a fan's blades, are left out.
 *
 * <h2>One affinity for every tree</h2>
 * <p>
 * Each tree of the forest holds its own sample, so two stored points are
 * related directly only by the few trees that store both. But a tree is also a
 * partition of the whole space, as a CART tree is: any point can be routed
 * through it. Each frame REFERENCE_POINTS of the forest's stored points are
 * drawn in proportion to their copies, and routed through CUT_TREES trees drawn
 * at random. In tree t two reference points have the affinity phi_t(v) =
 * exp(-R(B_v)/h) of the first node v whose cut parts them, R the sum of the
 * side lengths of v's data box, and one when they reach the same leaf. The
 * forest affinity W is the average over the drawn trees. Each tree is a nested
 * family of clusters, so its affinity matrix is a sum of nested blocks with
 * nonnegative weights, phi(v) - phi(parent); W is therefore positive
 * semidefinite with a unit diagonal.
 *
 * <p>
 * W is never formed. The reference points that share a node of the induced tree
 * are a contiguous range of one array, so a product with one tree's affinity is
 * two passes over its induced tree: subtree sums up, outside sums down. The
 * degrees, the cut and volume of any partition, and the products of the
 * relaxation all cost those passes, linear in the reference points per tree.
 *
 * <h2>The cut</h2>
 * <ul>
 * <li>Relaxation, for the number of clusters and a start: the slow eigenvectors
 * of D^-1/2 W D^-1/2, whose eigenvalues mu lie in [0, 1] since W is positive
 * semidefinite; 1 - mu is the relaxed normalized cut of a mode. The number of
 * clusters k is the mode before the largest ratio between successive relaxed
 * cuts. The start is k-means on the unit-normalized rows of the k leading
 * eigenvectors (Ng, Jordan and Weiss).</li>
 * <li>Descent, on the exact objective: with weights the degrees and kernel D^-1
 * W D^-1, k-means in the feature space of W is the k-way normalized cut
 * (Dhillon, Guan and Kulis). Since W is positive semidefinite, moving any point
 * to a strictly closer cluster lowers the normalized cut, so each sweep, one
 * product with the k cluster indicators, cannot raise it.</li>
 * <li>Representatives: each cluster is bisected, best cut first, while its
 * two-way normalized cut is at most SPLIT_NCUT (Shi and Malik's recursive
 * two-way cut). A piece is seeded by a median split along its principal axis
 * and refined by the same descent, on the trees induced on the piece alone. A
 * piece is represented by its member of largest affinity to the piece, and
 * sized by its share of the cluster. A long blade has cheap cuts across its
 * length, so it gets more representatives; a count that held last frame keeps a
 * SPLIT_HYSTERESIS margin.</li>
 * <li>The fan's points, routed: each point of the frame is routed through the
 * same trees; it parts from the reference points below the other child of every
 * node it passes, at that node's affinity, so one path per tree gives its
 * affinity to every cluster. It joins the cluster the descent would move it to.
 * CURE's side assigns each point to its nearest representative, as CURE
 * does.</li>
 * <li>The fan's points, Nystrom: beside that rule, each frame extends the
 * spectral start to the fan's points as Fowlkes, Belongie, Chung and Malik
 * extend a normalized cut from a sample: the same routing, with the leading
 * eigenvectors weighted in place of the cluster indicators, gives each point
 * its row, and the point takes the start's cluster whose centre of normalized
 * rows is nearest. The run ends with its agreement with the blades beside the
 * rule's (distance affinity only).</li>
 * </ul>
 *
 * <h2>Which coordinates the cut uses</h2>
 * <p>
 * With -Dwarmcuts.noise=m, each point of the star carries m more coordinates,
 * uniform on [-a, a] with a = -Dwarmcuts.noiseAmp, drawn afresh every frame.
 * Each frame the run reads how the relaxed cut responds to each coordinate's
 * scale: the derivative of its slow eigenvalues in the inverse multiplier of
 * the coordinate, one two-pass product per coordinate
 * (Snapshot.coordinateResponse), beside each coordinate's share of the
 * affinity-weighted range. A coordinate whose share of the path is the same for
 * every pair barely moves the cut. With -Dwarmcuts.reweight (on by default) a
 * second cut is solved on the same trees, no tree rebuilt, with each
 * coordinate's side weighted by its mean importance so far; its agreement with
 * the blades is reported beside the first. Each frame the coordinates are also
 * selected by importance per unit of range share, at the largest ratio between
 * successive values, as the number of clusters is read;
 * -Dwarmcuts.reweight=select (the default) solves the second cut on the
 * selected coordinates, "linear" weights them by importance, "off" skips it.
 *
 * <p>
 * Both clusterings of the reference points are scored by the same exact forest
 * normalized cut, and against the blades the fan was drawn from. Warm, as CURE
 * is warm: the reference points are new every frame, so the hand-over is
 * spatial. Each starts the relaxation from the eigenvector row of the nearest
 * reference point of the last frame, and the colours follow the overlap with
 * the last frame's clusters. CURE's warm start is kept as in Summarization,
 * only from frames on which it returned the five blades; its clusters take the
 * colours of the cut's clusters they share most reference points with, so a
 * blade has one colour in both panels.
 *
 * <h2>Affinities, and the dial</h2>
 * <p>
 * The key w switches the affinity. By distance (the default), exp(-R(B_v)/h)
 * with h a twentieth of the median root range: the chance that Poisson-many
 * root cuts, twenty on average, all miss the parting box. By isolation, the
 * probability that a random-cut descent has cut the parting box's region off
 * before it arrives, 1 - prod (1 - gap(u)/R(B_u)) over the vertices above,
 * gap(u) the empty space between the boxes of u's children: no parameter and no
 * distance. Both are the library's
 * {@link org.streamingalgorithms.randomcutforest.cut.Affinity}. The dial is a
 * mass, psi^v for v from 0 to 1: one point at the left, the cap of the passage
 * box, sqrt(psi), in the middle, and the root's psi at the right. It sets the
 * box of the ALOFT reading. Above the dial, the passage masses of the points
 * read are drawn, flagged in red over the others in black. The dial is dragged
 * at the bottom of the spectrum board or moved by [ and ], and every toggle
 * applies from the next frame.
 *
 * <p>
 * The isolines through the cut and the boxes are read from the forest, not from
 * either clustering, so they are the same in both panels; only their colours
 * differ. Keys: <b>space</b> pauses and <b>right arrow</b> steps, <b>d</b>
 * shows or hides the points, <b>t</b> the isolines, <b>c</b> cycles the boxes
 * of the reference points (GAP over PASSAGE, then GAP, CUT, PASSAGE and READING
 * alone, then none), <b>a</b> the anomaly boxes, <b>r</b> the representatives,
 * <b>i</b> the spectrum, <b>m</b> the anomaly readings, <b>p</b> the reference
 * set (kept from frame to frame, or drawn each frame), and <b>s</b> writes the
 * window to a png. Below the two panels, one row of boards: the anomaly
 * readings, the spectrum of relaxed cuts, and the keys.
 *
 * <h2>The reference set, and the order of a frame</h2>
 * <p>
 * By default (-Dwarmcuts.referenceMode=slow) the reference points are the same
 * points of the data from frame to frame, at their places in the frame just
 * inserted, with a share -Dwarmcuts.refresh of them replaced each frame; the
 * start of the relaxation and the colours are then handed over by identity.
 * With "fresh", or the key p, stored points are drawn anew every frame and the
 * hand-over is to the nearest point. The run ends with one line for the frames
 * cut each way. A frame is read in this order: the reference set of the forest
 * as it stands is measured once; every point read is then scored in one batch;
 * and only then is the frame inserted, point by point.
 *
 * <p>
 * Each frame, a ninth of its points are read against the forest as it stands
 * before the frame, by the anomaly readings of {@link AnomalyComparison}: five
 * readings of one escape race (inverse depth, codisplacement, displacement,
 * range escape, the diffusion across the separating cut), the transductive
 * forests TF_0 and TF_2, LOF, ALOFT (an anisotropic LOF on the trees), the
 * anisotropic (one-sided) Mahalanobis distance, and which way the data lie at
 * the cut and the passage boxes. Their rank correlations over every point read
 * so far, and the AUC of each for the points the score flags, fill the first
 * board; each frame line gives the range escape and the displacement of the
 * flagged and the other points read, and the run ends with all of them. The
 * readings are not timed; the forest cut, its extension to the fan, and CURE
 * are, with the bytes each allocates.
 * <p>
 * Run headless (-Djava.awt.headless=true) for the gif and the numbers;
 * -Dwarmcuts.frames=N shortens the run, -Dwarmcuts.trees=N changes CUT_TREES,
 * -Dwarmcuts.gif=false skips the gif, -Dwarmcuts.readings=false the anomaly
 * readings; -Dwarmcuts.affinity=distance|isolation and -Dwarmcuts.dial=v set
 * the toggles' starting values.
 */
public class WarmCuts implements Example {

    public static void main(String[] args) throws Exception {
        new WarmCuts().run();
    }

    @Override
    public String command() {
        return "warmcuts";
    }

    @Override
    public String description() {
        return "Forest normalized cuts on the forest's stored points, side by side with CURE";
    }

    /** Summarization's fan and forest, unchanged. */
    static final int DATA_SIZE = 2700;
    static final int SAMPLE_SIZE = 256;
    static final double TIME_DECAY = Double.parseDouble(System.getProperty("warmcuts.timeDecay", "0.00125"));
    static final int NUMBER_OF_TREES = 25;
    static final double RANGE = 15.0;
    /** The forest's seed and those of the draws, -Dwarmcuts.seed. */
    static final long SEED = Long.getLong("warmcuts.seed", 123);
    /**
     * Seed of the fan's data, -Dwarmcuts.dataSeed. Must not be 0:
     * NormalMixture.generateData treats 0 as new Random(), which makes every run
     * see different data.
     */
    static final int DATA_SEED = Integer.getInteger("warmcuts.dataSeed", 7);
    /**
     * The dataset that turns, -Dwarmcuts.data (see {@link PlanarData#of}): fan (the
     * default, five blades), fan:B, yinyang, clusters:K or csv:path; one that has
     * no coordinates of its own is scaled to radius 10, about the fan's.
     */
    static final PlanarData DATA = PlanarData.of(System.getProperty("warmcuts.data", "fan"), DATA_SIZE, DATA_SEED,
            10.0);
    /**
     * The true clusters, the classes of the dataset's labels (five blades of the
     * fan), against which the cuts and CURE are scored.
     */
    static final int BLADES = DATA.classes;

    /** Stored points drawn per frame, in proportion to their copies. */
    static final int REFERENCE_POINTS = Integer.getInteger("warmcuts.references", 300);

    /** Trees drawn at random each frame. Fewer is faster and noisier. */
    static final int CUT_TREES = Integer.getInteger("warmcuts.trees", NUMBER_OF_TREES);

    /**
     * The kernel scale h, as a fraction of the median root box's side-length sum.
     */
    static final double H_FRACTION = 0.05;

    /**
     * Noise coordinates appended to the star, -Dwarmcuts.noise (none by default),
     * each uniform on [-amplitude, amplitude], -Dwarmcuts.noiseAmp (11, the star's
     * reach, by default) and drawn afresh for every point of every frame: the
     * setting in which padded noise defeats uniform cut allocation. The blades and
     * the drawing stay in the first two coordinates.
     */
    static final int NOISE = Integer.getInteger("warmcuts.noise", 0);
    static final double NOISE_AMP = Double.parseDouble(System.getProperty("warmcuts.noiseAmp", "11"));

    /**
     * The second cut, solved each frame on the same trees beside the first,
     * -Dwarmcuts.reweight: "select" (the default) keeps the coordinates the
     * importances select so far, by the largest ratio between successive
     * importances per unit of range share, as the cluster count is read from the
     * relaxed cuts, and drops the others; "linear" weights each coordinate by its
     * mean importance; "off" solves no second cut. Distance affinity only.
     */
    static final String REWEIGHT = System.getProperty("warmcuts.reweight", "select");

    /**
     * The affinity, toggled by w: by distance, exp(-R(B_v) / h) with h the root's
     * range over 20; or by isolation, the probability that a random-cut descent has
     * cut the parting box's region off before it arrives.
     * -Dwarmcuts.affinity=distance|isolation.
     */
    static final String[] AFFINITIES = { "distance", "isolation" };
    static final int DISTANCE = 0, ISOLATION = 1;
    static final int AFFINITY = Arrays.asList(AFFINITIES).indexOf(System.getProperty("warmcuts.affinity", "distance"));

    /**
     * The dial, a mass: v in [0, 1] is psi^v points, from one at 0 through the cap
     * of the passage box, sqrt(psi), at 0.5 to the root at 1. It sets the box of
     * ALOFT. By default 0.625, one doubling above the cap: 2 sqrt(psi). A step of [
     * or ] is half a doubling at psi = 256.
     */
    static final double DIAL = Double.parseDouble(System.getProperty("warmcuts.dial", "0.625"));
    static final double DIAL_STEP = 0.0625;
    static final String[] DIAL_MARKS = { "1", "cap", "root" };
    static final double[] DIAL_AT = { 0.0, 0.5, 1.0 };

    /** The dial's mass, psi^v. */
    /** The star's two coordinates followed by NOISE uniform noise coordinates. */
    static float[] pad(float[] point, Random noise) {
        if (NOISE <= 0) {
            return point;
        }
        float[] out = Arrays.copyOf(point, point.length + NOISE);
        for (int j = point.length; j < out.length; j++) {
            out[j] = (float) (NOISE_AMP * (2 * noise.nextDouble() - 1));
        }
        return out;
    }

    static double dialMass(double v) {
        return Math.pow(SAMPLE_SIZE, v);
    }

    /** The pixels of the passage-mass band above the dial, on a board h high. */
    static int massBand(int h) {
        return (int) Math.round(0.4 * (h - Board.Dial.BAND));
    }

    /**
     * -Dwarmcuts.readings (true) reads every ninth point of each frame by the
     * forest's anomaly readings of {@link AnomalyComparison}, ALOFT among them, for
     * the readings table (key m); false skips them. The brute-force baselines LOF,
     * LOFT, COF and SOD stay off unless -Danomalies.classical=true (the scripts'
     * readings mode); without them their rows and columns show a dash.
     */
    static final boolean READINGS = Boolean.parseBoolean(System.getProperty("warmcuts.readings", "true"));

    /**
     * The reference set, toggled by p, -Dwarmcuts.referenceMode: "slow" (the
     * default) keeps the same points of the data from frame to frame, moved with
     * the data, and replaces a share -Dwarmcuts.refresh of them each frame, so the
     * start and the colours are handed over by identity; "fresh" draws stored
     * points anew every frame, in proportion to their copies, and hands over to the
     * nearest point.
     */
    static final boolean SLOW_REFERENCES = !"fresh".equals(System.getProperty("warmcuts.referenceMode", "slow"));
    static final double REFRESH = Double.parseDouble(System.getProperty("warmcuts.refresh", "0.03125"));

    /**
     * The collusive cut of each frame's partition, -Dwarmcuts.collusive (read by
     * default); g shows it on the left: a disc on each reference point with a
     * positive reading, wider with the reading, and the best block the pooled cut
     * approves, if any, in black.
     */
    static final boolean COLLUSIVE = Boolean.parseBoolean(System.getProperty("warmcuts.collusive", "true"));
    static final boolean COLLUSIVE_SHOWN = Boolean
            .parseBoolean(System.getProperty("warmcuts.collusive.shown", "false"));

    /**
     * The forest's thread pool, -Dwarmcuts.threads: the batch walks share the trees
     * out among that many threads. Zero keeps the forest sequential.
     */
    static final int THREADS = Integer.getInteger("warmcuts.threads", Runtime.getRuntime().availableProcessors() - 1);

    /** Largest cluster count considered: the cap Summarization hands CURE. */
    static final int K_MAX = 2 * BLADES + 2;

    /**
     * Smallest ratio between successive values that counts as a gap, for the
     * coordinates' selection as for the cluster count.
     */
    static final double MIN_JUMP = 2.0;

    /** The relaxed cut of a mode of eigenvalue mu, 1 - mu, at least zero. */
    static double relaxed(double mu) {
        return Math.max(0.0, 1.0 - mu);
    }

    /** A piece is bisected while its two-way normalized cut is at most this. */
    static final double SPLIT_NCUT = Double.parseDouble(System.getProperty("warmcuts.split", "0.5"));

    /** Relative margin in favour of the count a cluster had last frame. */
    static final double SPLIT_HYSTERESIS = 0.15;
    static final int MIN_PIECE = 8;
    static final int SPLIT_SWEEPS = 10;
    static final int MAX_REPRESENTATIVES = 8;

    /** Zero: counts from the cuts. Positive: every cluster gets this many. */
    static final int FIXED_REPRESENTATIVES = 0;

    /**
     * CURE as Summarization calls it; its representatives per cluster,
     * -Dwarmcuts.cureReps.
     */
    static final double CURE_SHRINKAGE = 0.05;
    static final int CURE_REPRESENTATIVES = Integer.getInteger("warmcuts.cureReps", 5);
    static final double CURE_SEPARATION = 0.5;
    static final boolean CURE_KEEP_ONLY_AT_TRUE_COUNT = true;

    /**
     * The isolines through the cut: every LINE_STRIDE-th point, before it is
     * inserted.
     */
    static final int LINE_STRIDE = 3;
    /** One in this many unflagged points of a frame is scored for escape. */
    static final int ESCAPE_STRIDE = 9;
    /**
     * The Kriging variance's nugget, against the unit diagonal of the forest
     * affinity.
     */
    static final double NUGGET = Double.parseDouble(System.getProperty("warmcuts.nugget", "1e-6"));
    static final int LINE_GRID = 150;
    static final Color LINES = new Color(150, 60, 170);

    /** At most this many reference points are asked for their boxes each frame. */
    static final int BOX_POINTS = 300;

    /** The box kinds and inks: the c key steps through them, then none. */
    static final String[] BOXES = { "GAP+PASSAGE", "GAP", "CUT", "PASSAGE", "READING" };
    static final int GAP_ALPHA = 70;
    static final int GAP_OUTLINE = 110;
    static final int PASSAGE_ALPHA = 10;
    static final int PASSAGE_OUTLINE = 22;
    static final int[][] INK_ALONE = { { GAP_ALPHA, GAP_OUTLINE }, { 24, 50 }, { PASSAGE_ALPHA, PASSAGE_OUTLINE },
            { 6, 14 } };

    static final boolean LIVE_PLOT = true;
    static final boolean SAVE_GIF = Boolean.parseBoolean(System.getProperty("warmcuts.gif", "true"));
    static final int PANEL_PX = 560;
    static final int FRAME_DELAY_MS = 8;
    static final int GIF_PANEL_PX = 480;
    /**
     * The bottom row: its height over a panel's, and each board's share of the
     * width.
     */
    static final double BOARD_HEIGHT = 0.46;
    static final double[] BOARD_WIDTHS = { 0.55, 0.18 };
    static final int GIF_DELAY_MS = 40;
    static final int SHOT_PANEL_PX = 1000;
    static final int REPORT_EVERY = 30;

    /** Summarization's palette: one hue per blade, no sixth on purpose. */
    static final Color[] PALETTE = { new Color(0x2A, 0x78, 0xD6), // blue
            new Color(0xEB, 0x78, 0x34), // orange
            new Color(0x1B, 0xAF, 0x7A), // aqua
            new Color(0x6D, 0x4D, 0xCC), // violet
            new Color(0xF2, 0xB5, 0x00), // yellow
    };
    static final Color OVERFLOW = new Color(125, 125, 125);
    static final Color ANOMALY = new Color(0xEE, 0x00, 0x00);
    static final Color INK = new Color(40, 40, 40);

    static Color clusterColor(int index) {
        return (index >= 0 && index < PALETTE.length) ? PALETTE[index] : OVERFLOW;
    }

    @Override
    public void run() throws Exception {
        int frames = Integer.getInteger("warmcuts.frames", 360);
        RandomCutForest forest = RandomCutForest.builder().numberOfTrees(NUMBER_OF_TREES).sampleSize(SAMPLE_SIZE)
                .dimensions(2 + NOISE).randomSeed(SEED).timeDecay(TIME_DECAY).parallelExecutionEnabled(THREADS > 0)
                .threadPoolSize(Math.max(THREADS, 0)).build();
        Random noiseDraw = new Random(SEED + 3);
        BasicThresholder thresholder = new BasicThresholder(0.0);
        if (DATA_SEED == 0) {
            throw new IllegalArgumentException("warmcuts.dataSeed must not be 0");
        }
        float[][] data = DATA.points;
        int[] blade = DATA.labels;
        // a fan's point in its own blade's frame, as z: along the blade (mean 5 +
        // BLADES / 2, sd 2) and across it (sd 1 / BLADES), as Fan draws them; other
        // datasets have no blades to read the face diagnostics against
        double[][] own = DATA.isFan() ? new double[data.length][] : null;
        for (int i = 0; own != null && i < data.length; i++) {
            float[] b = rotateClockWise(data[i], -2 * PI * blade[i] / BLADES);
            own[i] = new double[] { (b[0] - (5 + BLADES / 2)) / 2.0, b[1] * BLADES };
        }
        System.out.printf("data %s: %d points, %d classes%n", DATA.name, data.length, BLADES);

        boolean live = LIVE_PLOT && !GraphicsEnvironment.isHeadless();
        Pane pane = live ? Pane.open("Forest normalized cut | CURE (summarize)", RANGE, PANEL_PX)
                : Pane.offscreen(RANGE);
        Plot2D left = pane.left, right = pane.right;
        GifWriter gif = SAVE_GIF ? new GifWriter(new File("warm_cuts.gif"), GIF_DELAY_MS, true) : null;

        Toggles on = new Toggles();
        AtomicReference<List<Layer>> leftScene = new AtomicReference<>(new ArrayList<>());
        AtomicReference<List<Layer>> rightScene = new AtomicReference<>(new ArrayList<>());
        AtomicReference<List<List<Board.Card>>> boardScenes = new AtomicReference<>(
                Arrays.asList(new ArrayList<>(), new ArrayList<>(), new ArrayList<>()));
        AtomicInteger shotIndex = new AtomicInteger();
        // the keys live on the left panel; a toggle repaints both
        left.bindKey(KeyEvent.VK_D, "warmcuts.data", () -> flip(on.data, right));
        left.bindKey(KeyEvent.VK_T, "warmcuts.isolines", () -> flip(on.lines, right));
        left.bindKey(KeyEvent.VK_A, "warmcuts.anomaly", () -> flip(on.anomaly, right));
        left.bindKey(KeyEvent.VK_R, "warmcuts.reps", () -> flip(on.reps, right));
        left.bindKey(KeyEvent.VK_I, "warmcuts.spectrum", () -> flip(on.spectrum, pane.boards[1]));
        left.bindKey(KeyEvent.VK_M, "warmcuts.matrix", () -> flip(on.matrix, pane.boards[0]));
        Board.Dial dial = new Board.Dial("dial", DIAL_MARKS, DIAL_AT, DIAL, () -> true,
                v -> String.format("mass %.0f", dialMass(v)));
        left.bindKey(KeyEvent.VK_W, "warmcuts.affinity", () -> {
            on.affinity.set((on.affinity.get() + 1) % AFFINITIES.length);
            pane.boards[1].repaint();
            pane.boards[2].repaint();
        });
        left.bindKey(KeyEvent.VK_P, "warmcuts.references", () -> flip(on.slow, pane.boards[2]));
        left.bindKey(KeyEvent.VK_G, "warmcuts.collusive", () -> flip(on.collusive, pane.boards[2]));
        left.bindKey(KeyEvent.VK_OPEN_BRACKET, "warmcuts.dialDown", () -> {
            dial.nudge(-DIAL_STEP);
            pane.boards[1].repaint();
        });
        left.bindKey(KeyEvent.VK_CLOSE_BRACKET, "warmcuts.dialUp", () -> {
            dial.nudge(DIAL_STEP);
            pane.boards[1].repaint();
        });
        left.bindKey(KeyEvent.VK_C, "warmcuts.boxes", () -> {
            on.boxes.set(on.boxes.get() == BOXES.length - 1 ? -1 : on.boxes.get() + 1);
            right.repaint();
        });
        left.bindKey(KeyEvent.VK_S, "warmcuts.shot", () -> {
            if (leftScene.get().isEmpty()) {
                return;
            }
            File out = new File(String.format("warm_cuts_%02d.png", shotIndex.getAndIncrement()));
            try {
                ImageIO.write(compose(pane, leftScene.get(), rightScene.get(), boardScenes.get(), SHOT_PANEL_PX), "png",
                        out);
                System.out.println("wrote " + out.getName());
            } catch (IOException e) {
                System.out.println("screenshot failed: " + e.getMessage());
            }
        });
        KeysCard keys = new KeysCard().add("space", "pause", null).add("→", "step", null)
                .add("d", "points", KeysCard.onOff(on.data::get))
                .add("t", "isolines through the cut", KeysCard.onOff(on.lines::get))
                .add("c", "boxes", () -> on.boxes.get() < 0 ? "off" : BOXES[on.boxes.get()])
                .add("a", "anomaly boxes", KeysCard.onOff(on.anomaly::get))
                .add("r", "representatives", KeysCard.onOff(on.reps::get))
                .add("i", "spectrum", KeysCard.onOff(on.spectrum::get))
                .add("m", "anomaly readings", KeysCard.onOff(on.matrix::get))
                .add("w", "affinity", () -> AFFINITIES[on.affinity.get()])
                .add("p", "references", () -> on.slow.get() ? "slow" : "each frame")
                .add("g", "collusive cut", KeysCard.onOff(on.collusive::get))
                .add("[ ]", "dial, or drag it", () -> String.format("mass %.0f", dialMass(dial.value())))
                .add("s", "save png", null);
        System.out.printf("forest cut: %d reference points routed through %d of %d trees%n", REFERENCE_POINTS,
                Math.min(CUT_TREES, NUMBER_OF_TREES), NUMBER_OF_TREES);
        System.out.printf(
                "settings: seed %d, data seed %d, %d noise coordinates on [-%s, %s], affinity %s, references %s,"
                        + " CURE %d representatives, time decay %s, dial mass %.0f%n",
                SEED, DATA_SEED, NOISE, NOISE_AMP, NOISE_AMP, AFFINITIES[AFFINITY], SLOW_REFERENCES ? "slow" : "fresh",
                CURE_REPRESENTATIVES, TIME_DECAY, dialMass(DIAL));
        System.out.printf("machine: threads %d (forest pool %d, tree loops %s), %d processors, common pool %d; %s%n",
                THREADS, Math.max(THREADS, 0), (THREADS > 1) ? "parallel" : "sequential",
                Runtime.getRuntime().availableProcessors(),
                java.util.concurrent.ForkJoinPool.getCommonPoolParallelism(),
                org.streamingalgorithms.randomcutforest.tree.VectorSupport.describe());

        Warm warm = new Warm();
        Random draw = new Random(SEED + 1);
        List<ICluster<float[]>> oldSummary = null;
        Score score = new Score();
        // timed: the forest cut, its extension to the fan, and CURE; the rest is
        // example code
        // and the library's boxes that give each point its scale
        Nystrom nystrom = new Nystrom();
        Clock nystromClock = new Clock(), responseClock = new Clock(), reweightClock = new Clock();
        Coordinates coordinates = new Coordinates(2 + NOISE);
        Warm reweightedWarm = new Warm();
        Clock cutClock = new Clock(), fanClock = new Clock(), cureClock = new Clock(), collusiveClock = new Clock(),
                readingClock = new Clock(), drawClock = new Clock(), updateClock = new Clock(),
                assignClock = new Clock();
        Disagreements off = new Disagreements("over all frames", "cut", "CURE"),
                offFive = new Disagreements("where both found five", "cut", "CURE");
        long runStart = System.nanoTime();
        long gcStart = Clock.collectionMillis();
        int anomalies = 0, done = 0;
        AnomalyComparison comparison = new AnomalyComparison();
        // the slow reference set: which points of the data, and how many frames were
        // cut each way
        int[] referenceId = null;
        Random referenceDraw = new Random(SEED + 4);
        ReferenceTally slowTally = new ReferenceTally("slow"), freshTally = new ReferenceTally("each frame");
        CollusiveTally collusiveTally = new CollusiveTally();
        PointStore store = (PointStore) forest.getUpdateCoordinator().getStore();
        // the last frame's reference points and start: the forest the next frame's
        // points are read against, for the residuals of the comparison
        Snapshot lastSnap = null;
        Cuts lastCuts = null;

        for (int degree = 0; degree < frames; degree++) {
            float[][] frame = new float[data.length][];
            CutIsolines lines = new CutIsolines(-RANGE * 0.95, 2 * RANGE * 0.95, LINE_GRID, LINES);
            List<float[]> flagged = new ArrayList<>();
            for (int i = 0; i < data.length; i++) {
                frame[i] = pad(rotateClockWise(data[i], -2 * PI * degree / 360), noiseDraw);
            }
            // the toggles and the dial are read once a frame: a change takes effect from
            // this frame on
            double theta = dial.value();
            // every ninth point of the frame, read against the forest before the frame
            // the blade's long axis in this frame, and where the point lies in its blade
            final double turn = 2 * PI * degree / 360;
            IntFunction<double[]> where = (own == null) ? null : i -> {
                double t = 2 * PI * blade[i] / BLADES - turn;
                return new double[] { cos(t), -sin(t), own[i][0], own[i][1] };
            };
            final Snapshot before = lastSnap;
            final Cuts beforeCuts = lastCuts;
            AnomalyComparison.External residuals = points -> {
                if (before == null) {
                    return null;
                }
                double[] spectral = before.spectralResidual(points, beforeCuts);
                double[] kriging = before.krigingVariance(points, NUGGET);
                return (spectral == null || kriging == null) ? null : new double[][] { spectral, kriging };
            };
            readingClock.start();
            AnomalyComparison.Frame read = READINGS
                    ? comparison.read(forest, store, frame, ESCAPE_STRIDE, s -> thresholder.getPrimaryGrade(s) > 0,
                            dialMass(theta), where, residuals)
                    : new AnomalyComparison.Frame();
            readingClock.stop();
            boolean drawing = live || gif != null;
            updateClock.start();
            for (int i = 0; i < data.length; i++) {
                if (drawing && i % LINE_STRIDE == 0) {
                    lines.add(frame[i], LocalGeometryReaders.cutSpread(forest, frame[i]));
                }
                double s = forest.getAnomalyScore(frame[i]);
                if (thresholder.getPrimaryGrade(s) > 0) {
                    flagged.add(frame[i]);
                    anomalies++;
                }
                thresholder.update(s, 0);
                forest.update(frame[i]);
            }
            updateClock.stop();
            if (!forest.isOutputReady()) {
                continue;
            }

            int affinity = on.affinity.get();
            boolean slow = on.slow.get();
            float[][] kept = null;
            if (slow) {
                boolean[] replaced = new boolean[Math.min(REFERENCE_POINTS, data.length)];
                referenceId = ReferenceTally.refresh(referenceId, replaced, data.length, REFRESH, referenceDraw);
                kept = new float[referenceId.length][];
                for (int u = 0; u < referenceId.length; u++) {
                    kept[u] = frame[referenceId[u]];
                }
            }
            cutClock.start();
            long cutFrom = System.nanoTime();
            Snapshot snap = Snapshot.routed(forest, kept, REFERENCE_POINTS, CUT_TREES, draw, H_FRACTION,
                    affinity == ISOLATION);
            cutClock.stop();
            cutClock.start();
            Cuts cuts = warm.solve(snap);
            cutClock.stop();
            long cutNanos = System.nanoTime() - cutFrom;
            collusiveClock.start();
            cuts.collusive = COLLUSIVE ? snap.collusive(cuts.label, cuts.k, cuts.degree) : null;
            collusiveClock.stop();
            collusiveTally.add(cuts.collusive);
            lastSnap = (affinity != DISTANCE) ? null : snap;
            lastCuts = cuts;
            fanClock.start();
            assignClock.start();
            int[] fanCut = snap.assign(frame, cuts.label, cuts.k, cuts.degree);
            assignClock.stop();
            nystromClock.start();
            int[] fanNystrom = cuts.partition.assign(frame);
            nystromClock.stop();
            int[] referenceNystrom = (degree % REPORT_EVERY == 0) ? cuts.partition.assign(snap.point) : null;
            nystrom.add(cuts, fanCut, fanNystrom, referenceNystrom, Blades.ofFrame(blade, data.length));
            if (affinity == DISTANCE) {
                responseClock.start();
                double[][] response = snap.coordinateResponse(cuts);
                responseClock.stop();
                coordinates.add(response);
                if (!"off".equals(REWEIGHT) && response != null) {
                    reweightClock.start();
                    Snapshot weighted = snap.reweighted(
                            "linear".equals(REWEIGHT) ? coordinates.theta() : coordinates.selected(), H_FRACTION);
                    Cuts again = reweightedWarm.solve(weighted);
                    int[] fanAgain = weighted.assign(frame, again.label, again.k, again.degree);
                    int[] fanAgainNystrom = again.partition.assign(frame);
                    reweightClock.stop();
                    int[] truthHere = Blades.ofFrame(blade, data.length);
                    coordinates.addReweighted(again.k, Blades.agreement(fanAgain, again.k, truthHere, BLADES),
                            Blades.agreement(fanAgainNystrom, again.k, truthHere, BLADES));
                }
            }
            fanClock.stop();
            int[] truth = Blades.ofFrame(blade, data.length);
            Cuts shown = cuts;
            int[] fanShown = fanCut;

            cureClock.start();
            List<ICluster<float[]>> summary = forest.summarize(K_MAX, CURE_SHRINKAGE, CURE_REPRESENTATIVES,
                    CURE_SEPARATION, Summarizer::L2distance, oldSummary);
            cureClock.stop();
            if (!CURE_KEEP_ONLY_AT_TRUE_COUNT || summary.size() == BLADES) {
                oldSummary = summary;
            }
            int[] cureReference = nearestRepresentative(snap.point, summary);
            int[] cureColors = matchColors(cureReference, summary.size(), shown.label, shown.color, shown.k);
            double cureNcut = snap.ncut(cureReference, summary.size(), cuts.degree);
            int[] fanCure = nearestRepresentative(frame, summary);
            score.add(cuts.k, cuts.ncut, Blades.agreement(fanCut, cuts.k, truth, BLADES), summary.size(), cureNcut,
                    Blades.agreement(fanCure, summary.size(), truth, BLADES));
            off.add(frame, truth, fanCut, cuts.k, fanCure, summary.size());
            if (cuts.k == BLADES && summary.size() == BLADES) {
                offFive.add(frame, truth, fanCut, cuts.k, fanCure, summary.size());
            }
            {
                (slow ? slowTally : freshTally).add(cuts.k == BLADES, cuts.ncut, cuts.sweeps,
                        Blades.agreement(fanCut, cuts.k, truth, BLADES), cutNanos);
            }
            done++;

            String how = AFFINITIES[affinity];
            drawClock.start();
            if (drawing) { // the scenes, only when something is shown or saved
                View view = View.of(forest, frame, snap, flagged, null);
                List<Layer> ls = cutScene(view, snap, shown, fanShown, lines, on, how);
                List<Layer> rs = cureScene(view, summary, cureColors, cureReference, fanCure, cureNcut, lines, on);
                List<List<Board.Card>> cards = Arrays.asList(Collections.singletonList(comparison.card(on.matrix::get)),
                        Arrays.asList(new SpectrumCard(cuts, h -> Board.Dial.BAND + massBand(h), on.spectrum::get),
                                comparison.massCard(SAMPLE_SIZE, dial::value, WarmCuts::massBand), dial),
                        Collections.singletonList(keys));
                leftScene.set(ls);
                rightScene.set(rs);
                boardScenes.set(cards);
                if (live) {
                    left.render(ls);
                    right.render(rs);
                    for (int b = 0; b < pane.boards.length; b++) {
                        pane.boards[b].render(cards.get(b));
                    }
                    if (FRAME_DELAY_MS > 0) {
                        Thread.sleep(FRAME_DELAY_MS);
                    }
                }
                if (gif != null) {
                    gif.writeFrame(compose(pane, ls, rs, cards, GIF_PANEL_PX));
                }
                drawClock.stop();
                left.awaitResume();
                drawClock.start();
            }
            drawClock.stop();

            String head = String.format("cut %2d (gap x%5.1f) Ncut %.3f, %d sweeps, representatives %-16s", cuts.k,
                    cuts.jump, cuts.ncut, cuts.sweeps, cuts.representativeCounts());
            String readings = READINGS
                    ? String.format(" escape %.4f (%.4f) disp %5.1f (%4.1f)",
                            AnomalyComparison.mean(read.flagged, AnomalyComparison.RANGE_ESCAPE),
                            AnomalyComparison.mean(read.others, AnomalyComparison.RANGE_ESCAPE),
                            AnomalyComparison.mean(read.flagged, AnomalyComparison.DISPLACEMENT),
                            AnomalyComparison.mean(read.others, AnomalyComparison.DISPLACEMENT))
                    : " escape - disp - (warmcuts.readings=false)";
            System.out.printf("%3d  %s [%s] | CURE %2d Ncut %.3f | anom %3d%s%n", degree, head, how, summary.size(),
                    cureNcut, flagged.size(), readings);
            if ((degree + 1) % REPORT_EVERY == 0) {
                System.out.printf(
                        "[%3d deg] per frame: cut %s, fan %s, CURE %s, collusive %s, readings %s, drawing %s%n",
                        degree + 1, cutClock.per(done), fanClock.per(done), cureClock.per(done),
                        collusiveClock.per(done), readingClock.per(done), drawClock.per(done));
            }
        }
        score.print();
        off.print();
        offFive.print();
        slowTally.print();
        freshTally.print();
        collusiveTally.print();
        nystrom.print(nystromClock, done);
        coordinates.print(responseClock, reweightClock, done);
        if (done > 0) {
            System.out.printf("per frame: cut %s, fan %s, CURE %s; anomalies %.2f per frame%n", cutClock.per(done),
                    fanClock.per(done), cureClock.per(done), (double) anomalies / done);
            System.out.printf(
                    "          scoring and updating the frame %s, readings %s, collusive cut %s, drawing %s;"
                            + " %.1f ms per frame in all%n",
                    updateClock.per(done), readingClock.per(done), collusiveClock.per(done), drawClock.per(done),
                    (System.nanoTime() - runStart) / 1e6 / done);
            System.out
                    .printf("          of the fan: assignment by fixed-class means %s, by Nystrom %s (tab:fan's time is"
                            + " cut + assignment, CURE alone)%n", assignClock.per(done), nystromClock.per(done));
            System.out.printf("collections over the run: %d ms, whichever stage triggered them%n",
                    Clock.collectionMillis() - gcStart);
            comparison.print();
        }
        if (gif != null) {
            gif.close();
            System.out.println("wrote warm_cuts.gif");
        }
    }

    static void flip(AtomicBoolean flag, JComponent other) {
        flag.set(!flag.get());
        other.repaint();
    }

    /** The widths of the boards of the bottom row, for panels of px pixels. */
    static int[] boardWidths(int px) {
        int a = (int) Math.round(BOARD_WIDTHS[0] * 2 * px), b = (int) Math.round(BOARD_WIDTHS[1] * 2 * px);
        return new int[] { a, b, 2 * px - a - b };
    }

    static int boardHeight(int px) {
        return (int) Math.round(BOARD_HEIGHT * px);
    }

    /**
     * The two panels side by side, the cut on the left, and the boards below them.
     */
    static BufferedImage compose(Pane pane, List<Layer> ls, List<Layer> rs, List<List<Board.Card>> cards, int px) {
        int bh = boardHeight(px);
        int[] widths = boardWidths(px);
        BufferedImage all = new BufferedImage(2 * px, px + bh, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = all.createGraphics();
        g.drawImage(pane.left.renderImage(px, px, ls), 0, 0, null);
        g.drawImage(pane.right.renderImage(px, px, rs), px, 0, null);
        int x = 0;
        for (int b = 0; b < pane.boards.length; b++) {
            g.drawImage(pane.boards[b].renderImage(widths[b], bh, cards.get(b)), x, px, null);
            x += widths[b];
        }
        g.setColor(new Color(0, 0, 0, 60));
        g.drawLine(px, 0, px, px);
        g.drawLine(0, px, 2 * px, px);
        g.drawLine(widths[0], px, widths[0], px + bh);
        g.drawLine(widths[0] + widths[1], px, widths[0] + widths[1], px + bh);
        g.dispose();
        return all;
    }

    // ------------------------------------------------------------------
    // The cut
    // ------------------------------------------------------------------

    /**
     * Recursive two-way normalized cuts of one cluster, best first: a piece is
     * bisected while its cut is at most SPLIT_NCUT, with a SPLIT_HYSTERESIS margin
     * in favour of the count the cluster had last frame.
     */
    static List<Piece> pieces(Snapshot snap, int[] members, int previous) {
        List<Piece> done = new ArrayList<>();
        PriorityQueue<Piece> open = new PriorityQueue<>((a, b) -> Double.compare(a.splitNcut, b.splitNcut));
        Piece root = new Piece(snap, members);
        bisect(root);
        open.add(root);
        int pieces = 1;
        while (!open.isEmpty() && pieces < MAX_REPRESENTATIVES) {
            Piece p = open.peek();
            if (p.split == null) {
                break;
            }
            if (FIXED_REPRESENTATIVES > 0) {
                if (pieces >= FIXED_REPRESENTATIVES) {
                    break;
                }
            } else {
                double threshold = SPLIT_NCUT * (pieces < previous ? 1 + SPLIT_HYSTERESIS : 1 - SPLIT_HYSTERESIS);
                if (p.splitNcut > threshold) {
                    break;
                }
            }
            open.poll();
            for (int side = 0; side < 2; side++) {
                int size = 0;
                for (int x : p.split) {
                    size += (x == side) ? 1 : 0;
                }
                int[] part = new int[size];
                int at = 0;
                for (int u = 0; u < p.members.length; u++) {
                    if (p.split[u] == side) {
                        part[at++] = p.members[u];
                    }
                }
                Piece child = new Piece(snap, part);
                bisect(child);
                open.add(child);
            }
            pieces++;
        }
        done.addAll(open);
        return done;
    }

    /**
     * The best two-way normalized cut of a piece that the descent finds from a
     * median split along its principal axis.
     */
    static void bisect(Piece piece) {
        Snapshot sub = piece.sub;
        piece.degree = sub.degrees();
        int n = sub.n;
        if (n < MIN_PIECE) {
            return;
        }
        int d = sub.point[0].length;
        double[] mean = new double[d];
        for (float[] p : sub.point) {
            for (int j = 0; j < d; j++) {
                mean[j] += p[j] / (double) n;
            }
        }
        double[][] cov = new double[d][d];
        for (float[] p : sub.point) {
            for (int a = 0; a < d; a++) {
                for (int b = 0; b < d; b++) {
                    cov[a][b] += (p[a] - mean[a]) * (p[b] - mean[b]);
                }
            }
        }
        double[] axis = new double[d];
        Arrays.fill(axis, 1.0);
        for (int it = 0; it < 30; it++) {
            double[] next = new double[d];
            double norm = 0;
            for (int a = 0; a < d; a++) {
                for (int b = 0; b < d; b++) {
                    next[a] += cov[a][b] * axis[b];
                }
                norm += next[a] * next[a];
            }
            norm = Math.sqrt(norm);
            if (norm == 0) {
                break;
            }
            for (int a = 0; a < d; a++) {
                axis[a] = next[a] / norm;
            }
        }
        double[] projection = new double[n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                projection[i] += (sub.point[i][j] - mean[j]) * axis[j];
            }
        }
        double[] sorted = projection.clone();
        Arrays.sort(sorted);
        double median = sorted[n / 2];
        int[] label = new int[n];
        int ones = 0;
        for (int i = 0; i < n; i++) {
            label[i] = projection[i] >= median ? 1 : 0;
            ones += label[i];
        }
        if (ones == 0 || ones == n) {
            return;
        }
        sub.descend(label, 2, piece.degree, SPLIT_SWEEPS);
        piece.split = label;
        piece.splitNcut = sub.ncut(label, 2, piece.degree);
    }

    /**
     * A piece stands for itself by its member of largest affinity to the piece,
     * sized by its share of the cluster; the representatives of a cluster are
     * ordered along its principal axis, for drawing them as a chain.
     */
    static void representatives(Snapshot snap, List<Piece> pieces, int clusterSize, int c, Cuts cuts) {
        double cx = 0, cy = 0;
        int total = 0;
        for (Piece p : pieces) {
            for (int u : p.members) {
                cx += snap.point[u][0];
                cy += snap.point[u][1];
                total++;
            }
        }
        cx /= Math.max(total, 1);
        cy /= Math.max(total, 1);
        double xx = 0, xy = 0, yy = 0;
        for (Piece p : pieces) {
            for (int u : p.members) {
                double dx = snap.point[u][0] - cx, dy = snap.point[u][1] - cy;
                xx += dx * dx;
                xy += dx * dy;
                yy += dy * dy;
            }
        }
        double angle = 0.5 * Math.atan2(2 * xy, xx - yy);
        double ux = Math.cos(angle), uy = Math.sin(angle);
        List<double[]> found = new ArrayList<>(); // {x, y, share, projection}
        for (Piece p : pieces) {
            int best = 0;
            for (int i = 1; i < p.members.length; i++) {
                if (p.degree[i] > p.degree[best]) {
                    best = i;
                }
            }
            float[] q = snap.point[p.members[best]];
            found.add(new double[] { q[0], q[1], (double) p.members.length / Math.max(1, clusterSize),
                    (q[0] - cx) * ux + (q[1] - cy) * uy });
        }
        found.sort((a, b) -> Double.compare(a[3], b[3]));
        cuts.reps[c] = new double[found.size()][];
        cuts.repWeight[c] = new double[found.size()];
        for (int q = 0; q < found.size(); q++) {
            cuts.reps[c][q] = new double[] { found.get(q)[0], found.get(q)[1] };
            cuts.repWeight[c][q] = found.get(q)[2];
        }
    }

    // ------------------------------------------------------------------
    // Semi-supervision across the trees
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // CURE's side
    // ------------------------------------------------------------------

    /**
     * Colours for another partition of the reference points: each of its classes
     * takes the colour of the cut's cluster it shares most points with, largest
     * overlaps first, each colour once; a class left over takes the lowest colour
     * nobody uses.
     */
    static int[] matchColors(int[] label, int k, int[] cutLabel, int[] cutColor, int cutK) {
        long[][] overlap = new long[k][cutK];
        for (int i = 0; i < label.length; i++) {
            overlap[label[i]][cutLabel[i]]++;
        }
        List<long[]> pairs = new ArrayList<>();
        for (int c = 0; c < k; c++) {
            for (int d = 0; d < cutK; d++) {
                if (overlap[c][d] > 0) {
                    pairs.add(new long[] { overlap[c][d], c, d });
                }
            }
        }
        pairs.sort((a, b) -> Long.compare(b[0], a[0]));
        int[] color = new int[k];
        Arrays.fill(color, -1);
        Set<Integer> taken = new HashSet<>();
        for (long[] pair : pairs) {
            int c = (int) pair[1];
            int colour = cutColor[(int) pair[2]];
            if (color[c] >= 0 || taken.contains(colour)) {
                continue;
            }
            color[c] = colour;
            taken.add(colour);
        }
        for (int d = 0; d < cutK; d++) {
            taken.add(cutColor[d]); // a leftover class does not borrow a colour the cut shows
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

    /** Each point takes the cluster of its nearest CURE representative. */
    static int[] nearestRepresentative(float[][] points, List<ICluster<float[]>> summary) {
        int[] out = new int[points.length];
        for (int i = 0; i < points.length; i++) {
            double best = Double.MAX_VALUE;
            for (int c = 0; c < summary.size(); c++) {
                for (Weighted<float[]> rep : summary.get(c).getRepresentatives()) {
                    double d = VectorSupport.L2distance(points[i], rep.index);
                    if (d < best) {
                        best = d;
                        out[i] = c;
                    }
                }
            }
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Drawing
    // ------------------------------------------------------------------

    /**
     * A box around q as a polygon, from offsets: box[i] below q on axis i, box[i +
     * d] above.
     */
    static double[][] boxPolygon(float[] q, double[] box) {
        int d = q.length;
        double x0 = q[0] - box[0], x1 = q[0] + box[d];
        double y0 = q[1] - box[1], y1 = q[1] + box[1 + d];
        return new double[][] { { x0, y0 }, { x1, y0 }, { x1, y1 }, { x0, y1 } };
    }

    /**
     * The boxes, the anomaly boxes and the fan's points, in one clustering's
     * colours.
     */
    static void addShared(List<Layer> scene, View view, int[] referenceLabel, int[] fanLabel, Color[] palette,
            CutIsolines lines, Toggles on) {
        if (!view.owner.isEmpty() && palette.length > 0) {
            int[] owner = new int[view.owner.size()];
            for (int b = 0; b < owner.length; b++) {
                owner[b] = referenceLabel[view.owner.get(b)];
            }
            // passage under gap when both are drawn, then each kind alone
            scene.add(new BoxUnionLayer(view.boxes.get(2), owner, palette, () -> on.boxes.get() == 0, PASSAGE_ALPHA,
                    PASSAGE_OUTLINE));
            scene.add(new BoxUnionLayer(view.boxes.get(0), owner, palette, () -> on.boxes.get() == 0, GAP_ALPHA,
                    GAP_OUTLINE));
            for (int kind = 0; kind < 4; kind++) {
                int alone = kind + 1;
                scene.add(new BoxUnionLayer(view.boxes.get(kind), owner, palette, () -> on.boxes.get() == alone,
                        INK_ALONE[kind][0], INK_ALONE[kind][1]));
            }
        }
        if (!view.anomalyBoxes.isEmpty()) {
            scene.add(new BoxUnionLayer(view.anomalyBoxes, new int[view.anomalyBoxes.size()], new Color[] { ANOMALY },
                    on.anomaly::get, 75, 0));
        }
        Map<Integer, List<float[]>> byCluster = new HashMap<>();
        for (int i = 0; i < view.frame.length; i++) {
            byCluster.computeIfAbsent(fanLabel[i], c -> new ArrayList<>()).add(view.frame[i]);
        }
        for (Map.Entry<Integer, List<float[]>> e : byCluster.entrySet()) {
            Color col = (e.getKey() >= 0 && e.getKey() < palette.length) ? palette[e.getKey()] : OVERFLOW;
            scene.add(Layers.when(on.data::get, Layers.dots(e.getValue().toArray(new float[0][]),
                    new Color(col.getRed(), col.getGreen(), col.getBlue(), 120), 1.6)));
        }
        scene.add(Layers.when(on.lines::get, lines));
    }

    static List<Layer> cutScene(View view, Snapshot snap, Cuts cuts, int[] fanLabel, CutIsolines lines, Toggles on,
            String affinity) {
        List<Layer> scene = new ArrayList<>();
        Color[] palette = new Color[cuts.k];
        for (int c = 0; c < cuts.k; c++) {
            palette[c] = clusterColor(cuts.color[c]);
        }
        addShared(scene, view, cuts.label, fanLabel, palette, lines, on);
        // a representative is drawn when it stands for more than five percent of its
        // cluster, as Summarization draws CURE's
        for (int c = 0; c < cuts.k; c++) {
            List<double[]> rp = new ArrayList<>();
            List<Double> rw = new ArrayList<>();
            for (int q = 0; q < cuts.reps[c].length; q++) {
                if (cuts.repWeight[c][q] > 0.05) {
                    rp.add(cuts.reps[c][q]);
                    rw.add(cuts.repWeight[c][q]);
                }
            }
            if (rp.isEmpty()) {
                continue;
            }
            double[][] chain = rp.toArray(new double[0][]);
            double[] w = rw.stream().mapToDouble(Double::doubleValue).toArray();
            if (chain.length > 1) {
                scene.add(Layers.when(on.reps::get, Layers.polyline(chain, palette[c], false, 0, 1.6f)));
            }
            scene.add(Layers.when(on.reps::get, Layers.weightedDots(chain, w, palette[c], 3.0, 13.0)));
        }
        scene.add(Layers.label(-0.93 * RANGE, 0.9 * RANGE,
                String.format("forest normalized cut: %d clusters, Ncut %.3f", cuts.k, cuts.ncut), INK));
        scene.add(Layers.label(-0.93 * RANGE, 0.82 * RANGE,
                String.format("%d points routed through %d trees, affinity %s", snap.n, snap.trees, affinity), INK));
        Snapshot.Collusive cc = cuts.collusive;
        if (cc != null) {
            List<double[]> at = new ArrayList<>();
            List<Double> weight = new ArrayList<>();
            double largest = 0;
            for (double v : cc.cc) {
                largest = Math.max(largest, v);
            }
            for (int i = 0; i < snap.n && largest > 0; i++) {
                if (cc.cc[i] > 1e-12) {
                    at.add(new double[] { snap.point[i][0], snap.point[i][1] });
                    weight.add(cc.cc[i] / largest);
                }
            }
            if (!at.isEmpty()) {
                scene.add(Layers.when(on.collusive::get,
                        Layers.weightedDots(at.toArray(new double[0][]),
                                weight.stream().mapToDouble(Double::doubleValue).toArray(), new Color(40, 40, 40, 110),
                                0.6, 8.0)));
            }
            if (cc.approved > 0 && cc.block != null) {
                float[][] block = new float[cc.block.length][];
                for (int q = 0; q < block.length; q++) {
                    block[q] = snap.point[cc.block[q]];
                }
                scene.add(Layers.when(on.collusive::get, Layers.dots(block, Color.BLACK, 3.0)));
            }
            scene.add(Layers.when(on.collusive::get, Layers.label(-0.93 * RANGE, 0.74 * RANGE,
                    String.format("collusive cut: %d points positive, largest %.1e", at.size(), largest), INK)));
            scene.add(Layers.when(on.collusive::get, Layers.label(-0.93 * RANGE, 0.66 * RANGE,
                    String.format("%d trees propose a block, the pooled cut approves %d%s", cc.proposing, cc.approved,
                            (cc.approved > 0)
                                    ? String.format(" (best: %d points, gain %.1e)", cc.block.length, cc.bestGain)
                                    : ""),
                    INK)));
        }
        return scene;
    }

    static List<Layer> cureScene(View view, List<ICluster<float[]>> summary, int[] cureColors, int[] referenceLabel,
            int[] fanLabel, double ncut, CutIsolines lines, Toggles on) {
        List<Layer> scene = new ArrayList<>();
        Color[] palette = new Color[summary.size()];
        for (int c = 0; c < summary.size(); c++) {
            palette[c] = clusterColor(cureColors[c]);
        }
        addShared(scene, view, referenceLabel, fanLabel, palette, lines, on);
        for (int c = 0; c < summary.size(); c++) {
            double weight = summary.get(c).getWeight();
            List<double[]> rp = new ArrayList<>();
            List<Double> rw = new ArrayList<>();
            for (Weighted<float[]> rep : summary.get(c).getRepresentatives()) {
                double t = rep.weight / weight;
                if (t > 0.05) {
                    rp.add(new double[] { rep.index[0], rep.index[1] });
                    rw.add(t);
                }
            }
            if (rp.isEmpty()) {
                continue;
            }
            int[] ord = angleOrder(rp);
            double[][] ring = new double[ord.length][];
            double[] w = new double[ord.length];
            for (int q = 0; q < ord.length; q++) {
                ring[q] = rp.get(ord[q]);
                w[q] = rw.get(ord[q]);
            }
            scene.add(Layers.when(on.reps::get, Layers.polyline(ring, palette[c], true, 40, 1.6f)));
            scene.add(Layers.when(on.reps::get, Layers.weightedDots(ring, w, palette[c], 3.0, 13.0)));
        }
        scene.add(Layers.label(-0.93 * RANGE, 0.9 * RANGE,
                String.format("CURE (summarize): %d clusters, forest Ncut %.3f", summary.size(), ncut), INK));
        scene.add(Layers.label(-0.93 * RANGE, 0.82 * RANGE, "scored on the same points and trees", INK));
        return scene;
    }

    static int[] angleOrder(List<double[]> pts) {
        double cx = 0, cy = 0;
        for (double[] p : pts) {
            cx += p[0];
            cy += p[1];
        }
        final double fcx = cx / pts.size(), fcy = cy / pts.size();
        Integer[] idx = new Integer[pts.size()];
        for (int k = 0; k < idx.length; k++) {
            idx[k] = k;
        }
        Arrays.sort(idx, (a, b) -> Double.compare(Math.atan2(pts.get(a)[1] - fcy, pts.get(a)[0] - fcx),
                Math.atan2(pts.get(b)[1] - fcy, pts.get(b)[0] - fcx)));
        int[] out = new int[idx.length];
        for (int k = 0; k < idx.length; k++) {
            out[k] = idx[k];
        }
        return out;
    }

    /**
     * WarmCuts with its settings written here, to edit by hand and run from an IDE.
     * Each line stands in for a -D option of the same name and is used only when
     * that option is not given on the command line, so the command line still wins.
     * The settings must be made before WarmCuts is first touched, which is why they
     * live in a class of their own.
     */
    public static final class Run {

        private Run() {
        }

        static void settings() {
            // the data: extra noise coordinates, each uniform on [-noiseAmp, noiseAmp]
            set("warmcuts.noise", 8);
            set("warmcuts.noiseAmp", 0.5);

            // the forest and the reference set
            set("warmcuts.timeDecay", 1.0 / 800);
            set("warmcuts.references", 300);
            set("warmcuts.referenceMode", "slow"); // or "fresh": drawn anew each frame, as in the write-up's tables
            set("warmcuts.refresh", 1.0 / 32); // share of the slow reference set replaced each frame

            // the run: seeds of the forest (and the draws) and of the data
            set("warmcuts.seed", 123);
            set("warmcuts.dataSeed", 7);
            set("warmcuts.frames", 360);
            set("warmcuts.gif", false); // write warm_cuts.gif when run without a window
            set("warmcuts.readings", true); // the anomaly comparison (LOF, COF, SOD stay off: anomalies.classical)
            set("warmcuts.collusive", true); // read the collusive cut
            set("warmcuts.collusive.shown", false); // and start with it drawn (key g)
            // set("warmcuts.threads", 4); // workers of the batch reading; default: all
            // processors
        }

        private static void set(String name, Object value) {
            if (System.getProperty(name) == null) {
                System.setProperty(name, String.valueOf(value));
            }
        }

        public static void main(String[] args) throws Exception {
            settings();
            WarmCuts.main(args);
        }
    }
}
