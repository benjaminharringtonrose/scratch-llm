import Svg, { Path } from "react-native-svg";
import { colors } from "@/theme";

const BUBBLE =
  "M22 7h20c9.4 0 17 7.6 17 17v7c0 9.4-7.6 17-17 17H29l-11.6 8.4c-1.2.9-2.9-.2-2.5-1.7l1.8-7.2C9.6 44.7 5 38.4 5 31v-7C5 14.6 12.6 7 22 7z";

/** Three claw marks, each a bowed stroke that tapers to a point at both ends. */
const SCRATCHES =
  "M17.5 38.5Q27.06 28.94 28.5 15.5Q21.11 26.09 17.5 38.5Z" +
  "M27 42Q38.08 29.27 40 12.5Q31.49 26.36 27 42Z" +
  "M38.5 37Q46.69 29.54 47.5 18.5Q41.11 26.83 38.5 37Z";

/** Scratch's mark: a chat bubble with claw scratches through it. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 64 64" accessibilityElementsHidden>
      <Path d={BUBBLE} fill={colors.accent} />
      <Path d={SCRATCHES} fill={colors.accentInk} />
    </Svg>
  );
}
