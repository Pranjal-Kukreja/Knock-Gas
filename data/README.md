# Shared knocks

Recordings that users chose to share from the Knock Check app (the opt-in box on the Add cylinder screen). They are committed by the app's upload function (`app/api/upload.js`) to the branch **`user-data`** of this repository, so that the live app is not redeployed with every upload.

Layout on that branch:

```
data/<cylinder id>/check-<n>/audio/knock_p<part>_<k>_spot-<spot>.wav   16-bit mono clip of one good knock
data/<cylinder id>/check-<n>/meta_p<part>.json                          what was shared with it
```

`<cylinder id>` is a random code made by the phone, not a name. `meta` holds: the cylinder size, the tare weight and the weight on a scale if the user typed them, the app's own estimate, the time of the check, and the spot and sample rate of each clip. The true gas level is known only when a weight was given.

Everything here is public. Clips are not checked for background voices.
