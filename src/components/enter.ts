import { Easing, Keyframe, ReduceMotion } from "react-native-reanimated";

/** Gap between one item's entrance and the next: small, so the content arrives almost together. */
const STAGGER_MS = 60;
const DURATION_MS = 650;

/**
 * Entrance for the new-chat screen: a slow fade with a short rise that eases out, no spring.
 * Skipped when the system Reduce Motion setting is on.
 */
export function enter(index: number) {
  return new Keyframe({
    0: { opacity: 0, transform: [{ translateY: 6 }] },
    100: { opacity: 1, transform: [{ translateY: 0 }], easing: Easing.out(Easing.cubic) },
  })
    .duration(DURATION_MS)
    .delay(index * STAGGER_MS)
    .reduceMotion(ReduceMotion.System);
}
