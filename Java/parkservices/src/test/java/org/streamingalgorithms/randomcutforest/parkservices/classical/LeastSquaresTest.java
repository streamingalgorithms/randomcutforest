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

package org.streamingalgorithms.randomcutforest.parkservices.classical;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class LeastSquaresTest {

    static final double[][] Z = { { 1, 0, 2 }, { 1, 1, -1 }, { 1, 2, 0.5 }, { 1, 3, 3 }, { 1, 4, -2 } };

    @Test
    public void solvesAnExactSystemAgainAfterReset() {
        double[] beta = { 0.5, -1.25, 2 };
        LeastSquares solver = new LeastSquares(3);
        double[] answer = new double[3];
        for (int round = 0; round < 2; round++) {
            solver.reset();
            for (double[] row : Z) {
                double y = 0;
                for (int j = 0; j < beta.length; j++) {
                    y += row[j] * beta[j];
                }
                solver.add(row, y);
            }
            solver.solve(answer);
            assertArrayEquals(beta, answer, 1e-8);
            solver.solve(answer); // solving again changes nothing
            assertArrayEquals(beta, answer, 1e-8);
        }
    }

    @Test
    public void minimizesTheSumOfSquares() {
        // the residuals of the solution are orthogonal to every column
        Random random = new Random(4);
        LeastSquares solver = new LeastSquares(3);
        double[][] rows = new double[50][];
        double[] y = new double[50];
        for (int i = 0; i < rows.length; i++) {
            rows[i] = new double[] { 1, random.nextGaussian(), random.nextGaussian() };
            y[i] = random.nextGaussian();
            solver.add(rows[i], y[i]);
        }
        double[] beta = new double[3];
        solver.solve(beta);
        for (int j = 0; j < 3; j++) {
            double dot = 0;
            for (int i = 0; i < rows.length; i++) {
                double r = y[i] - (beta[0] * rows[i][0] + beta[1] * rows[i][1] + beta[2] * rows[i][2]);
                dot += r * rows[i][j];
            }
            assertEquals(0, dot, 1e-6);
        }
    }

    @Test
    public void collinearColumnsStillGiveAFit() {
        // the second column is twice the first: the ridge keeps the factorization
        // finite and the fitted values right
        LeastSquares solver = new LeastSquares(2);
        for (int i = 1; i <= 10; i++) {
            solver.add(new double[] { i, 2 * i }, 3.0 * i);
        }
        double[] beta = new double[2];
        solver.solve(beta);
        assertTrue(Double.isFinite(beta[0]) && Double.isFinite(beta[1]));
        assertEquals(3, beta[0] + 2 * beta[1], 1e-4);
    }
}
