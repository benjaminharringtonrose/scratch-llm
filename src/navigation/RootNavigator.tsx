import { createDrawerNavigator } from "@react-navigation/drawer";
import { ChatScreen } from "@/components/ChatScreen";
import { HowItWorksScreen } from "@/components/HowItWorksScreen";
import { colors } from "@/theme";

export type RootDrawerParamList = {
  Chat: undefined;
  HowItWorks: undefined;
};

const Drawer = createDrawerNavigator<RootDrawerParamList>();

export function RootNavigator() {
  return (
    <Drawer.Navigator
      initialRouteName="Chat"
      screenOptions={{
        headerShown: false,
        drawerPosition: "left",
        drawerType: "slide",
        swipeEdgeWidth: 48,
        overlayColor: colors.overlay,
        drawerStyle: {
          backgroundColor: colors.drawer,
          width: 280,
        },
        drawerActiveTintColor: colors.ink,
        drawerInactiveTintColor: colors.body,
        drawerActiveBackgroundColor: colors.drawerActive,
        drawerLabelStyle: {
          fontSize: 16,
          fontWeight: "600",
        },
        drawerItemStyle: {
          borderRadius: 10,
        },
      }}
    >
      <Drawer.Screen
        name="Chat"
        component={ChatScreen}
        options={{ title: "Chat" }}
      />
      <Drawer.Screen
        name="HowItWorks"
        component={HowItWorksScreen}
        options={{ title: "How it works" }}
      />
    </Drawer.Navigator>
  );
}
