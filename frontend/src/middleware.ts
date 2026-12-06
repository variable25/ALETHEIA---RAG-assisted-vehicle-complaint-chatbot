import { NextResponse, type NextRequest } from "next/server";

// Without the admin cookie, /admin pages go straight to /login on the server, so the admin page never
// flashes before the redirect (FR-ADM-01). The API still checks the cookie itself on every admin call;
// an expired cookie is caught there and the page then redirects as before.
const ADMIN_COOKIE = "aletheia_admin";

export function middleware(request: NextRequest) {
  if (!request.cookies.has(ADMIN_COOKIE)) {
    return NextResponse.redirect(new URL("/login", request.url));
  }
  return NextResponse.next();
}

export const config = { matcher: ["/admin", "/admin/:path*"] };
