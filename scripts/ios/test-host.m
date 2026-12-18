// What makes a barz test binary an app on an iPhone. iOS kills an app that has not finished
// launching 20 seconds after it started (the launch watchdog, 0x8BADF00D), and a test
// binary, which only runs its tests, never does. Linked into the binary as its entry
// (scripts/ios/check.sh: `-e _barz_test_host_main`), this starts an application whose
// delegate, once launched, runs the binary's own `main` (the test harness) on a thread of
// its own and exits with its status. The tests then take as long as they take, in one
// launch.
#import <UIKit/UIKit.h>
#include <pthread.h>
#include <stdlib.h>

// The test harness's.
extern int main(int argc, char **argv);

static int host_argc;
static char **host_argv;

static void *run_tests(void *unused) {
  (void)unused;
  exit(main(host_argc, host_argv));
}

@interface BarzTestHost : UIResponder <UIApplicationDelegate>
@end

@implementation BarzTestHost
- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)options {
  // The main thread's stack size, which a secondary thread is not given by default: the
  // tests' own threads are the harness's, but with one test thread it runs them on this.
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstacksize(&attributes, 8 << 20);
  pthread_t thread;
  if (pthread_create(&thread, &attributes, run_tests, NULL) != 0) {
    exit(70);
  }
  pthread_detach(thread);
  return YES;
}
@end

// The application's one scene, named by the app's Info.plist: iOS refuses to run an app that
// has not taken up scenes. It shows nothing.
@interface BarzTestScene : UIResponder <UIWindowSceneDelegate>
@end

@implementation BarzTestScene
@end

int barz_test_host_main(int argc, char **argv) {
  host_argc = argc;
  host_argv = argv;
  @autoreleasepool {
    return UIApplicationMain(argc, argv, nil, @"BarzTestHost");
  }
}
