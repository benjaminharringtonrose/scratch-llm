import { createDrawerNavigator } from "@react-navigation/drawer";
import { createNativeStackNavigator } from "@react-navigation/native-stack";
import { ChatDrawer } from "@/components/ChatDrawer";
import { ChatScreen } from "@/screens/ChatScreen";
import { HowItWorksScreen } from "@/screens/HowItWorksScreen";
import { LearnScreen } from "@/screens/LearnScreen";
import { MenuButton } from "@/components/MenuButton";
import { HeaderDrawerProvider } from "@/navigation/drawerProgress";
import { colors } from "@/theme";

export type RootDrawerParamList = {
  Chat: { chatId?: string } | undefined;
  HowItWorks: undefined;
  Learn: undefined;
};

export type RootStackParamList = {
  Main: undefined;
};

const Stack = createNativeStackNavigator<RootStackParamList>();
const Drawer = createDrawerNavigator<RootDrawerParamList>();

function DrawerNavigator() {
  return (
    <Drawer.Navigator
      initialRouteName="Chat"
      drawerContent={(props) => <ChatDrawer {...props} />}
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
      <Drawer.Screen
        name="Learn"
        component={LearnScreen}
        options={{ title: "Watch it learn" }}
      />
    </Drawer.Navigator>
  );
}

export function RootNavigator() {
  return (
    <HeaderDrawerProvider>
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
    </HeaderDrawerProvider>
  );
}
