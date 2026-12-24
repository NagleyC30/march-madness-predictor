# The family league: setup

The league is invite-only. People sign in with Google, and only addresses on your
guest list can pick. You do this setup once; it's free and takes about 15 minutes.
Never paste the secrets below into a chat, an email or this repository.

You need your site's address, like `https://something.streamlit.app`. Below it's
written as `https://YOUR-APP.streamlit.app`.

## 1. Tell Google about the site

1. Open [console.cloud.google.com](https://console.cloud.google.com), sign in, and
   create a project (top left, **Select a project → New project**). Call it `BOB`.
2. Search for **Google Auth Platform** and press **Get started**. App name `BOB`,
   your email for support and contact, audience **External**. Finish.
3. Open **Branding** and fill in, then save. Leave the logo empty (a logo makes
   Google review the site):

   - Application home page: `https://YOUR-APP.streamlit.app`
   - Privacy policy link: `https://YOUR-APP.streamlit.app/?page=privacy`
   - Authorized domain: `YOUR-APP.streamlit.app`

   You can skip "verify branding". Google then shows your site's address instead of
   the name `BOB` when people sign in.
4. Open **Audience** and press **Publish app**. Without this, only people you also
   list at Google could sign in. The site asks only for a name and email address,
   so Google doesn't need to review it.
5. Open **Clients → Create client**. Type **Web application**. Under **Authorized
   redirect URIs**, add exactly:

   ```
   https://YOUR-APP.streamlit.app/oauth2callback
   ```

6. Press **Create** and keep the window open: it shows the **Client ID** and
   **Client secret**.

## 2. Tell the site about Google

In Streamlit Cloud, open the app's **Settings → Secrets**. Keep what's there, and
add this at the bottom with your own values:

```toml
[auth]
redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
cookie_secret = "a long random password you make up (40+ letters and numbers)"
client_id = "from Google"
client_secret = "from Google"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"

[league]
owner_email = "your Google address"
owner_name = "the name your family sees"
```

`owner_password` stays at the very top of the file, above the first `[section]`,
if you use it. Save; the site restarts in a minute.

## 3. Try it, then invite people

1. On **Me vs The BOBs**, press **Sign in with Google**. You should see
   "Signed in as Owner", and all your old picks.
2. Open the **Family league** tab, and add each person's Google address and name.
3. Send them the site's link. They press **Sign in with Google** on the same page.

The league starts the day you send the first invite, and standings count from then.

## Confidence points

From the week of January 4, 2027, every pick also gets a number: 10 for the game
you're surest about, down to 1, each used once a week. A right pick earns its number.
It's a second game on the same picks, so the straight-up standings don't change.

- The number locks with the pick, because locking shows you the BOBs' picks.
- Until then you can move numbers around. Giving a game a number that another draft
  has swaps the two.
- Each BOB gives its own picks 10 down to 1, from its highest percentage to its lowest.
- A game you skip, or one that's postponed, earns nothing.

## The weekly recap

The **Family league** tab makes a picture of any week: standings, best call and
worst miss. Press **Download picture** and drop it in the family chat. It's complete
once Sunday's games are scored, by Monday morning. The best call is the right pick
that BOB gave the least chance; the worst miss is the wrong pick BOB gave the least.

## If something goes wrong

- **"redirect_uri_mismatch"**: the address in Google and in the secrets must match
  letter for letter, including `/oauth2callback` and no extra slash.
- **"isn't on the guest list"**: they signed in with a different Google address
  than the one you invited. The message shows which one they used.
- **"Access blocked" or "app is being tested"**: step 1.4 (Publish app) was missed.

## Who can see what

- Your picks and drafts are yours. Others see a pick only once they've locked
  their own pick for that game, or it has tipped off.
- Visitors who aren't signed in see nothing about a game before it tips, and never
  see the league.
- Email addresses are stored in the picks database and shown only to you.
