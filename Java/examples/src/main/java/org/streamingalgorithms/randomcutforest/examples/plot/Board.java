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

package org.streamingalgorithms.randomcutforest.examples.plot;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;
import java.util.function.BooleanSupplier;
import java.util.function.DoubleFunction;

import javax.swing.JPanel;

/**
 * A panel for tables, legends and controls: cards drawn in pixels, with no
 * axes, beside or below a {@link Plot2D}.
 */
public final class Board extends JPanel {

    /** Something drawn on a board of w by h pixels. */
    public interface Card {
        void draw(Graphics2D g, int w, int h);
    }

    /** A card that also takes the pointer. */
    public interface Control extends Card {
        /**
         * A press (pressed true) or a drag at (x, y) on a board of w by h pixels.
         * Returns whether it took the pointer, so the board repaints.
         */
        boolean pointer(int x, int y, int w, int h, boolean pressed);

        default void release() {
        }
    }

    private volatile List<Card> cards = new ArrayList<>();

    public Board() {
        setBackground(Color.WHITE);
        MouseAdapter mouse = new MouseAdapter() {
            @Override
            public void mousePressed(MouseEvent e) {
                forward(e, true);
            }

            @Override
            public void mouseDragged(MouseEvent e) {
                forward(e, false);
            }

            @Override
            public void mouseReleased(MouseEvent e) {
                for (Card card : cards) {
                    if (card instanceof Control) {
                        ((Control) card).release();
                    }
                }
            }
        };
        addMouseListener(mouse);
        addMouseMotionListener(mouse);
    }

    private void forward(MouseEvent e, boolean pressed) {
        boolean took = false;
        for (Card card : cards) {
            if (card instanceof Control) {
                took |= ((Control) card).pointer(e.getX(), e.getY(), getWidth(), getHeight(), pressed);
            }
        }
        if (took) {
            repaint();
        }
    }

    public void render(List<Card> scene) {
        this.cards = scene;
        repaint();
    }

    public BufferedImage renderImage(int w, int h, List<Card> scene) {
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = img.createGraphics();
        paintCards(g2, w, h, scene);
        g2.dispose();
        return img;
    }

    private static void paintCards(Graphics2D g2, int w, int h, List<Card> scene) {
        g2.setColor(Color.WHITE);
        g2.fillRect(0, 0, w, h);
        for (Card card : scene) {
            card.draw(g2, w, h);
        }
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        paintCards((Graphics2D) g, getWidth(), getHeight(), cards);
    }

    /**
     * A dial on [0, 1] along the bottom BAND pixels of its board, with named marks;
     * pressed or dragged anywhere in the band, it takes the pointer's position,
     * rounded to STEP and caught by a mark within CATCH. While active is false it
     * is drawn pale and ignores the pointer. Its label shows the value through
     * format. Reads and writes may come from any thread.
     */
    public static final class Dial implements Control {
        public static final int BAND = 34;
        private static final double STEP = 0.01, CATCH = 0.02;
        private static final int INSET = 16;
        private static final Color INK = new Color(40, 40, 40), TRACK = new Color(150, 150, 150),
                KNOB = new Color(150, 60, 170), PALE = new Color(200, 200, 200);

        private final String name;
        private final String[] marks;
        private final double[] at;
        private final BooleanSupplier active;
        private final DoubleFunction<String> format;
        private volatile double value;
        private boolean dragging;

        public Dial(String name, String[] marks, double[] at, double value) {
            this(name, marks, at, value, () -> true);
        }

        public Dial(String name, String[] marks, double[] at, double value, BooleanSupplier active) {
            this(name, marks, at, value, active, v -> String.format("%.2f", v));
        }

        public Dial(String name, String[] marks, double[] at, double value, BooleanSupplier active,
                DoubleFunction<String> format) {
            this.name = name;
            this.marks = marks.clone();
            this.at = at.clone();
            this.active = active;
            this.format = format;
            set(value);
        }

        /** Where value v in [0, 1] sits on the track of a board w pixels wide. */
        public static int trackX(double v, int w) {
            return (int) Math.round(INSET + v * (w - 2 * INSET));
        }

        public double value() {
            return value;
        }

        public void set(double v) {
            double x = Math.max(0, Math.min(1, Math.round(v / STEP) * STEP));
            for (double a : at) {
                if (Math.abs(x - a) <= CATCH) {
                    x = a;
                }
            }
            value = x;
        }

        public void nudge(double delta) {
            set(value + delta);
        }

        @Override
        public boolean pointer(int x, int y, int w, int h, boolean pressed) {
            if (pressed) {
                dragging = y >= h - BAND && active.getAsBoolean();
            }
            if (!dragging) {
                return false;
            }
            set((double) (x - INSET) / Math.max(1, w - 2 * INSET));
            return true;
        }

        @Override
        public void release() {
            dragging = false;
        }

        @Override
        public void draw(Graphics2D g, int w, int h) {
            Graphics2D g2 = (Graphics2D) g.create();
            try {
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
                g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 9.5f));
                FontMetrics fm = g2.getFontMetrics();
                int top = h - BAND, x0 = INSET, x1 = w - INSET, ty = top + 15;
                boolean on = active.getAsBoolean();
                Color ink = on ? INK : PALE;
                g2.setColor(on ? TRACK : PALE);
                g2.setStroke(new BasicStroke(1.5f));
                g2.drawLine(x0, ty, x1, ty);
                g2.setColor(ink);
                for (int i = 0; i < marks.length; i++) {
                    int mx = (int) Math.round(x0 + at[i] * (x1 - x0));
                    g2.drawLine(mx, ty - 3, mx, ty + 3);
                    int sw = fm.stringWidth(marks[i]);
                    int sx = Math.max(2, Math.min(w - 2 - sw, mx - sw / 2));
                    g2.drawString(marks[i], sx, ty + 5 + fm.getAscent());
                }
                int kx = (int) Math.round(x0 + value * (x1 - x0));
                g2.setColor(on ? KNOB : PALE);
                g2.fillOval(kx - 5, ty - 5, 10, 10);
                String label = on ? name + " " + format.apply(value) : name + " (per point only)";
                int lw = fm.stringWidth(label);
                g2.setColor(ink);
                g2.drawString(label, Math.max(2, Math.min(w - 2 - lw, kx - lw / 2)), ty - 7);
            } finally {
                g2.dispose();
            }
        }
    }
}
