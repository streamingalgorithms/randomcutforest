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

/** The last values of a stream, in a ring, read from the newest backwards. */
final class History {
    final double[] ring;
    long count;

    History(int capacity) {
        ring = new double[capacity];
    }

    void add(double value) {
        ring[(int) (count % ring.length)] = value;
        count++;
    }

    /** The value k steps back; k = 0 is the newest. */
    double back(int k) {
        return ring[(int) ((count - 1 - k) % ring.length)];
    }

    /** The newest n values, oldest first, into into[0 .. n). */
    void last(int n, double[] into) {
        for (int i = 0; i < n; i++) {
            into[i] = back(n - 1 - i);
        }
    }
}