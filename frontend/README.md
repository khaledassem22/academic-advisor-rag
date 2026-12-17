# Academic Advisor — Frontend Starter

A responsive vanilla HTML/CSS/JavaScript frontend based on the supplied NexaAi reference screenshot. The original emblem has been cropped from the supplied reference image and reused in the UI; the product wordmark is changed to **Academic Advisor**.

## Run

Open `index.html` in a browser. For a local development server, run:

```bash
python -m http.server 5500
```

Then open `http://localhost:5500`.

## Included UI

- Student login and registration screens
- Separate Admin login tab
- Student welcome/chat screen with AI/CS department selection
- Suggested academic prompts and source-reference display
- Admin overview and PDF document management interface
- Responsive sidebar and mobile layout

## Important integration notes

This is a frontend starter, not a production authentication system. Without a backend, login is a visual preview and document uploads are held only in browser memory. The registration form intentionally does not create a fake account. Connect the FastAPI endpoints before real use.

`app.js` has a configurable `API_BASE_URL` and starter integration points for:
- `POST /auth/register`
- `POST /auth/login`
- `POST /chat`

The admin document upload/list/replace/delete endpoints should be connected to the final backend contract. Confirm exact endpoint paths and payloads with the backend developer before integration.

## Design fidelity

The supplied reference image is treated as the visual source of truth: charcoal interface, emerald glow, left navigation, centered welcome hero, suggestion cards, and bottom composer. The emblem asset is a crop of the original icon in the screenshot, not a newly invented logo.
