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

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;

/**
 * The adaptive Dormand-Prince 5(4) integrator (Dormand and Prince, J. Comput.
 * Appl. Math. 6, 1980), the method of MATLAB's ode45: a fifth-order step with
 * an embedded fourth-order error estimate, first-same-as-last. A step is
 * accepted when the root mean square over the coordinates of error / (atol +
 * rtol * max(|y|, |y new|)) is at most one; the next step is scaled by 0.9
 * e^(-1/5), held in [0.2, 5] after an acceptance and in [0.1, 0.5] after a
 * rejection, and never exceeds maxStep. Steps are clipped to land exactly on
 * each requested time, so that observations at fixed intervals are states of
 * the integration itself, not interpolations.
 * <p>
 * It is not a bitwise reproduction of ode45, whose step selection and dense
 * output differ; chaotic trajectories of the two separate over long times
 * however accurate both are. Allocates at construction only.
 */
public final class DormandPrince {
    static final double C2 = 1.0 / 5, C3 = 3.0 / 10, C4 = 4.0 / 5, C5 = 8.0 / 9;
    static final double A21 = 1.0 / 5;
    static final double A31 = 3.0 / 40, A32 = 9.0 / 40;
    static final double A41 = 44.0 / 45, A42 = -56.0 / 15, A43 = 32.0 / 9;
    static final double A51 = 19372.0 / 6561, A52 = -25360.0 / 2187, A53 = 64448.0 / 6561, A54 = -212.0 / 729;
    static final double A61 = 9017.0 / 3168, A62 = -355.0 / 33, A63 = 46732.0 / 5247, A64 = 49.0 / 176,
            A65 = -5103.0 / 18656;
    // the fifth-order weights, which are also the last stage's coefficients
    static final double B1 = 35.0 / 384, B3 = 500.0 / 1113, B4 = 125.0 / 192, B5 = -2187.0 / 6784, B6 = 11.0 / 84;
    // fifth- minus fourth-order weights
    static final double E1 = B1 - 5179.0 / 57600, E3 = B3 - 7571.0 / 16695, E4 = B4 - 393.0 / 640,
            E5 = B5 + 92097.0 / 339200, E6 = B6 - 187.0 / 2100, E7 = -1.0 / 40;

    final OdeSystem system;
    final double rtol, atol, maxStep;
    final double[] state, trial, stage;
    final double[] k1, k2, k3, k4, k5, k6, k7;
    double time, step;
    boolean firstStage; // k1 holds f(state)
    long accepted, rejected;

    public DormandPrince(OdeSystem system, double[] initial, double rtol, double atol, double maxStep) {
        checkArgument(system != null, "system is null");
        checkArgument(initial != null && initial.length == system.dimension(), "initial state of the wrong length");
        for (double v : initial) {
            checkArgument(Double.isFinite(v), "initial state must be finite");
        }
        checkArgument(rtol > 0 && atol > 0 && maxStep > 0 && Double.isFinite(rtol) && Double.isFinite(atol)
                && Double.isFinite(maxStep), "tolerances and maxStep must be positive and finite");
        this.system = system;
        this.rtol = rtol;
        this.atol = atol;
        this.maxStep = maxStep;
        int d = initial.length;
        state = initial.clone();
        trial = new double[d];
        stage = new double[d];
        k1 = new double[d];
        k2 = new double[d];
        k3 = new double[d];
        k4 = new double[d];
        k5 = new double[d];
        k6 = new double[d];
        k7 = new double[d];
        step = Math.min(0.001, maxStep);
    }

    public double time() {
        return time;
    }

    public long acceptedSteps() {
        return accepted;
    }

    public long rejectedSteps() {
        return rejected;
    }

    /** Copies the current state into into[0 .. dimension). */
    public void state(double[] into) {
        System.arraycopy(state, 0, into, 0, state.length);
    }

    /** Integrates forward to time target, which must not be earlier than now. */
    public void advanceTo(double target) {
        checkArgument(Double.isFinite(target) && target >= time, "cannot integrate backward");
        long attempts = 0;
        while (time < target) {
            checkState(++attempts <= 10_000_000L, "too many steps in one interval");
            double remaining = target - time;
            double h = Math.min(Math.min(step, maxStep), remaining);
            checkState(time + h > time, "step underflow");
            double error = trialStep(h);
            if (error <= 1.0) {
                System.arraycopy(trial, 0, state, 0, state.length);
                System.arraycopy(k7, 0, k1, 0, k1.length); // first same as last
                firstStage = true;
                time = (h == remaining) ? target : time + h;
                accepted++;
                double factor = (error == 0) ? 5.0 : Math.max(0.2, Math.min(5.0, 0.9 * Math.pow(error, -0.2)));
                step = Math.min(maxStep, h * factor);
            } else {
                rejected++;
                double factor = Double.isFinite(error) ? Math.max(0.1, Math.min(0.5, 0.9 * Math.pow(error, -0.2)))
                        : 0.1;
                step = h * factor;
            }
        }
    }

    // one trial step of size h from the current state; the scaled error norm, or
    // infinity when the trial is not finite
    double trialStep(double h) {
        int d = state.length;
        if (!firstStage) {
            system.derivative(state, k1);
            firstStage = true;
        }
        for (int i = 0; i < d; i++) {
            stage[i] = state[i] + h * A21 * k1[i];
        }
        system.derivative(stage, k2);
        for (int i = 0; i < d; i++) {
            stage[i] = state[i] + h * (A31 * k1[i] + A32 * k2[i]);
        }
        system.derivative(stage, k3);
        for (int i = 0; i < d; i++) {
            stage[i] = state[i] + h * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
        }
        system.derivative(stage, k4);
        for (int i = 0; i < d; i++) {
            stage[i] = state[i] + h * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
        }
        system.derivative(stage, k5);
        for (int i = 0; i < d; i++) {
            stage[i] = state[i] + h * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
        }
        system.derivative(stage, k6);
        for (int i = 0; i < d; i++) {
            trial[i] = state[i] + h * (B1 * k1[i] + B3 * k3[i] + B4 * k4[i] + B5 * k5[i] + B6 * k6[i]);
        }
        system.derivative(trial, k7);
        double sum = 0;
        for (int i = 0; i < d; i++) {
            if (!Double.isFinite(trial[i])) {
                return Double.POSITIVE_INFINITY;
            }
            double e = h * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
            double scale = atol + rtol * Math.max(Math.abs(state[i]), Math.abs(trial[i]));
            sum += (e / scale) * (e / scale);
        }
        double norm = Math.sqrt(sum / d);
        return Double.isFinite(norm) ? norm : Double.POSITIVE_INFINITY;
    }
}
