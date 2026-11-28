import { DarkTheme, type Theme } from '@react-navigation/native';
import { colors } from './colors';

export const navigationTheme: Theme = {
  ...DarkTheme,
  colors: {
    ...DarkTheme.colors,
    primary: colors.accent,
    background: colors.canvas,
    card: colors.drawer,
    text: colors.ink,
    border: colors.hairline,
    notification: colors.accent,
  },
};

export { colors };
