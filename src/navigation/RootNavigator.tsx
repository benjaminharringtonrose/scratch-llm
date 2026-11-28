import {
  createDrawerNavigator,
  DrawerContent,
  type DrawerContentComponentProps,
} from "@react-navigation/drawer";
import { DrawerActions } from "@react-navigation/native";
import { createNativeStackNavigator } from "@react-navigation/native-stack";
import { ChatScreen } from "@/components/ChatScreen";
import { HowItWorksScreen } from "@/components/HowItWorksScreen";
import { MenuButton, setOpenDrawer } from "@/components/MenuButton";
import { colors } from "@/theme";

export type RootDrawerParamList = {
  Chat: undefined;
  HowItWorks: undefined;
};

export type RootStackParamList = {
  Main: undefined;
};

const Stack = createNativeStackNavigator<RootStackParamList>();
const Drawer = createDrawerNavigator<RootDrawerParamList>();

function ConnectedDrawerContent(props: DrawerContentComponentProps) {
  setOpenDrawer(() => props.navigation.dispatch(DrawerActions.openDrawer()));
  return <DrawerContent {...props} />;
}

function DrawerNavigator() {
  return (
    <Drawer.Navigator
      initialRouteName="Chat"
      drawerContent={(props) => <ConnectedDrawerContent {...props} />}
      screenOptions={{
        headerShown: false,
        drawerPosition: "left",
        drawerType: "slide",
        swipeEdgeWidth: 48,
        overlayColor: colors.overlay,
        drawerStyle: {
          paddingTop: 50,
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

export function RootNavigator() {
  return (
    <Stack.Navigator>
      <Stack.Screen
        name="Main"
        component={DrawerNavigator}
        options={{
          title: "",
          headerTransparent: true,
          headerShadowVisible: false,
          headerTintColor: colors.ink,
          headerLeft: () => <MenuButton />,
        }}
      />
    </Stack.Navigator>
  );
}
