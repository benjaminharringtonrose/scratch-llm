import { createDrawerNavigator } from "@react-navigation/drawer";
import { ChatScreen } from "@/components/ChatScreen";
import { HowItWorksScreen } from "@/components/HowItWorksScreen";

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
        overlayColor: "rgba(0, 0, 0, 0.45)",
        drawerStyle: {
          backgroundColor: "#1a1814",
          width: 280,
        },
        drawerActiveTintColor: "#f4efe6",
        drawerInactiveTintColor: "#c8bbaa",
        drawerActiveBackgroundColor: "#2a2622",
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
