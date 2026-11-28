import { DrawerActions, useNavigation } from '@react-navigation/native';
import { Pressable, StyleSheet, View } from 'react-native';
import { colors } from '@/theme';

export function MenuButton() {
  const navigation = useNavigation();
  return (
    <Pressable
      onPress={() => navigation.dispatch(DrawerActions.openDrawer())}
      hitSlop={10}
      accessibilityRole="button"
      accessibilityLabel="Open menu"
      style={styles.button}
    >
      <View style={styles.bar} />
      <View style={styles.bar} />
      <View style={styles.bar} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  button: {
    width: 32,
    height: 32,
    justifyContent: 'center',
    gap: 5,
  },
  bar: {
    height: 2,
    borderRadius: 1,
    backgroundColor: colors.ink,
  },
});
