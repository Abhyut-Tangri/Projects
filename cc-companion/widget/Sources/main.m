// CCStatus — menu-bar state indicator for Claude Code (Objective-C build).
//
// Functionally identical to Sources/main.swift (the SwiftUI MenuBarExtra
// variant); this AppKit NSStatusItem version exists because it compiles with
// clang alone and does not depend on Swift module interfaces, which are
// broken on a mismatched Command Line Tools install. Once CLT is repaired,
// build.sh can be pointed back at main.swift.
//
// Pure consumer of the claude-code-state-detection contract: reads
// ~/.claude/cc-state/state.json and watches the directory. No Accessibility,
// no Input Monitoring — file reads only.

#import <AppKit/AppKit.h>

@interface CCStatusController : NSObject <NSApplicationDelegate, NSMenuDelegate>
@property (strong) NSStatusItem *statusItem;
@property (strong) NSString *stateDir;
@property (strong) NSDictionary *current;   // parsed state.json (nil = unknown)
@property (assign) NSInteger activeSessions;
@property (strong) NSDate *lastMtime;
@property (strong) dispatch_source_t dirSource;
@end

@implementation CCStatusController

- (void)applicationDidFinishLaunching:(NSNotification *)note {
    NSString *env = NSProcessInfo.processInfo.environment[@"CC_STATE_DIR"];
    self.stateDir = env ?: [NSHomeDirectory() stringByAppendingPathComponent:@".claude/cc-state"];

    self.statusItem = [NSStatusBar.systemStatusBar statusItemWithLength:NSVariableStatusItemLength];
    self.statusItem.button.imagePosition = NSImageLeft;

    NSMenu *menu = [[NSMenu alloc] init];
    menu.delegate = self;   // rebuilt on every open via menuNeedsUpdate:
    self.statusItem.menu = menu;

    [self reload];
    [self watchDirectory];
    // Fallback mtime poll (skill §3) — also keeps the icon fresh if the
    // vnode source misses a rename-based atomic replace.
    [NSTimer scheduledTimerWithTimeInterval:0.4 repeats:YES block:^(NSTimer *t) {
        NSString *path = [self.stateDir stringByAppendingPathComponent:@"state.json"];
        NSDate *m = [NSFileManager.defaultManager attributesOfItemAtPath:path error:nil].fileModificationDate;
        if (m != self.lastMtime && ![m isEqualToDate:self.lastMtime]) {
            self.lastMtime = m;
            [self reload];
        }
    }];
}

- (void)watchDirectory {
    int fd = open(self.stateDir.fileSystemRepresentation, O_EVTONLY);
    if (fd < 0) return;
    self.dirSource = dispatch_source_create(DISPATCH_SOURCE_TYPE_VNODE, fd,
        DISPATCH_VNODE_WRITE, dispatch_get_main_queue());
    dispatch_source_set_event_handler(self.dirSource, ^{ [self reload]; });
    dispatch_source_set_cancel_handler(self.dirSource, ^{ close(fd); });
    dispatch_resume(self.dirSource);
}

- (NSDictionary *)parseJSONAt:(NSString *)path {
    NSData *data = [NSData dataWithContentsOfFile:path];
    if (!data) return nil;
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    return [obj isKindOfClass:NSDictionary.class] ? obj : nil;
}

- (void)reload {
    self.current = [self parseJSONAt:[self.stateDir stringByAppendingPathComponent:@"state.json"]];
    self.activeSessions = [self countActiveSessions];
    [self refreshButton];
}

- (NSInteger)countActiveSessions {
    NSString *dir = [self.stateDir stringByAppendingPathComponent:@"sessions"];
    NSArray *files = [NSFileManager.defaultManager contentsOfDirectoryAtPath:dir error:nil];
    NSInteger n = 0;
    for (NSString *f in files) {
        if (![f hasSuffix:@".json"]) continue;
        NSDictionary *s = [self parseJSONAt:[dir stringByAppendingPathComponent:f]];
        NSString *state = s[@"state"];
        if (state && ![state isEqualToString:@"ended"]) n++;
    }
    return n;
}

- (NSString *)state    { return self.current[@"state"] ?: @"unknown"; }
- (BOOL)question       { return [self.current[@"question"] boolValue]; }

- (NSString *)iconPath {
    NSString *s = self.state;
    NSString *name = @"cc_idle";          // idle, ended, unknown
    if ([s isEqualToString:@"working"])           name = @"cc_working";
    if ([s isEqualToString:@"waiting_for_input"]) name = @"cc_waiting";
    if ([s isEqualToString:@"error"])             name = @"cc_waiting";
    return [NSHomeDirectory() stringByAppendingFormat:
            @"/.claude/cc-companion/assets/%@.png", name];
}

- (NSString *)label {
    NSString *s = self.state;
    if ([s isEqualToString:@"working"])           return @"Working";
    if ([s isEqualToString:@"waiting_for_input"]) return @"Waiting";
    if ([s isEqualToString:@"idle"])              return self.question ? @"Answer?" : @"Idle";
    if ([s isEqualToString:@"ended"])             return @"Ended";
    if ([s isEqualToString:@"error"])             return @"Error";
    return @"Unknown";
}

- (NSString *)timeSinceUpdate {
    long long ms = [self.current[@"updated_at_epoch_ms"] longLongValue];
    if (ms <= 0) return @"never";
    NSInteger secs = (NSInteger)([NSDate.date timeIntervalSince1970] - ms / 1000.0);
    if (secs < 5)    return @"just now";
    if (secs < 60)   return [NSString stringWithFormat:@"%lds ago", (long)secs];
    if (secs < 3600) return [NSString stringWithFormat:@"%ldm ago", (long)(secs / 60)];
    return [NSString stringWithFormat:@"%ldh %ldm ago", (long)(secs / 3600), (long)((secs % 3600) / 60)];
}

- (BOOL)showLabel {
    return ![NSUserDefaults.standardUserDefaults boolForKey:@"hideLabel"];
}

- (void)refreshButton {
    // Loaded uncached on purpose: overwrite the PNGs in assets/ and the next
    // state change picks them up without restarting the widget.
    NSImage *img = [[NSImage alloc] initWithContentsOfFile:self.iconPath];
    if (img && img.size.height > 0) {
        CGFloat h = 18, w = img.size.width * (h / img.size.height);
        img.size = NSMakeSize(w, h);            // ~18pt tall, aspect preserved
        img.template = NO;                       // keep the coral, no tinting
        img.accessibilityDescription = self.label;
    }
    self.statusItem.button.image = img;
    NSString *title = self.label;
    if (self.activeSessions > 1)
        title = [NSString stringWithFormat:@"%@ (%ld)", title, (long)self.activeSessions];
    // Label hideable from the menu; if the asset failed to load, keep the
    // label regardless so the item is never blank.
    if (self.showLabel || !img)
        self.statusItem.button.title = img ? [@" " stringByAppendingString:title] : title;
    else
        self.statusItem.button.title = @"";
}

- (void)menuNeedsUpdate:(NSMenu *)menu {
    [self reload];
    [menu removeAllItems];

    void (^info)(NSString *) = ^(NSString *text) {
        NSMenuItem *it = [[NSMenuItem alloc] initWithTitle:text action:nil keyEquivalent:@""];
        it.enabled = NO;
        [menu addItem:it];
    };
    info([NSString stringWithFormat:@"Claude: %@", self.label]);
    NSString *cwd = self.current[@"cwd"];
    info([NSString stringWithFormat:@"Project: %@",
          cwd.length ? cwd.lastPathComponent : @"—"]);
    NSString *message = [self.current[@"message"] isKindOfClass:NSString.class] ? self.current[@"message"] : nil;
    if (message.length) {
        if (message.length > 80) message = [[message substringToIndex:80] stringByAppendingString:@"…"];
        info(message);
    }
    info([NSString stringWithFormat:@"Updated %@", self.timeSinceUpdate]);
    if (self.activeSessions > 1)
        info([NSString stringWithFormat:@"%ld sessions", (long)self.activeSessions]);

    [menu addItem:NSMenuItem.separatorItem];
    [[menu addItemWithTitle:@"Silence Alarm" action:@selector(silenceAlarm:) keyEquivalent:@""] setTarget:self];
    [[menu addItemWithTitle:@"Snooze 10 min" action:@selector(snoozeAlarm:) keyEquivalent:@""] setTarget:self];
    [menu addItem:NSMenuItem.separatorItem];
    NSMenuItem *labelItem = [menu addItemWithTitle:@"Show Label"
                                            action:@selector(toggleLabel:) keyEquivalent:@""];
    labelItem.target = self;
    labelItem.state = self.showLabel ? NSControlStateValueOn : NSControlStateValueOff;
    [menu addItem:NSMenuItem.separatorItem];
    [[menu addItemWithTitle:@"Quit" action:@selector(terminate:) keyEquivalent:@"q"] setTarget:NSApp];
}

// The one intentional cross-tool touch: alarm control shells out to the
// waker CLI so alarm logic stays inside Tool 1.
- (void)runWaker:(NSArray<NSString *> *)args {
    NSString *env = NSProcessInfo.processInfo.environment[@"CC_WAKER"];
    NSArray *candidates = @[
        env ?: @"",
        [NSHomeDirectory() stringByAppendingPathComponent:@".claude/cc-companion/bin/waker"],
        [self.stateDir stringByAppendingPathComponent:@"bin/waker"],
        @"/usr/local/bin/waker",
    ];
    NSString *waker = nil;
    for (NSString *c in candidates)
        if (c.length && [NSFileManager.defaultManager isExecutableFileAtPath:c]) { waker = c; break; }
    if (!waker) return;
    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/bin/bash"];
    task.arguments = [@[waker] arrayByAddingObjectsFromArray:args];
    [task launch];
}

- (void)silenceAlarm:(id)sender { [self runWaker:@[@"stop"]]; }
- (void)snoozeAlarm:(id)sender  { [self runWaker:@[@"snooze", @"10"]]; }

- (void)toggleLabel:(id)sender {
    NSUserDefaults *d = NSUserDefaults.standardUserDefaults;
    [d setBool:self.showLabel forKey:@"hideLabel"];  // showing -> hide, hidden -> show
    [self refreshButton];
}

@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
        CCStatusController *controller = [[CCStatusController alloc] init];
        app.delegate = controller;
        [app run];
    }
    return 0;
}
