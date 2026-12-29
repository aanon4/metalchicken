import SwiftUI

/// A scroll view that stays at its end while the content grows, until the
/// user scrolls up; scrolling back to the end, or setting `following` (a new
/// question), follows again. (`defaultScrollAnchor(.bottom)` stops following
/// for good once the user has scrolled, and cannot be told to resume.)
struct FollowingScroll<Content: View>: View {
    @Binding var following: Bool
    @ViewBuilder let content: Content
    @State private var position = ScrollPosition(edge: .top)

    private struct Place: Equatable { var offset, content, view: CGFloat }

    var body: some View {
        ScrollView { content }
            .scrollPosition($position)
            .onScrollGeometryChange(for: Place.self) {
                Place(offset: $0.contentOffset.y + $0.contentInsets.top, content: $0.contentSize.height,
                      view: $0.containerSize.height - $0.contentInsets.top - $0.contentInsets.bottom)
            } action: { old, new in
                // Up without the content or view changing size to cause it: the user.
                if new.offset < old.offset - 0.5, new.content >= old.content, new.view == old.view {
                    following = false
                } else if new.content == old.content, new.view == old.view, new.offset + new.view >= new.content - 4 {
                    following = true
                }
                if following, new.offset + new.view < new.content - 1 { position.scrollTo(edge: .bottom) }
            }
    }
}
