/**
 * ThingSpeak & Wi-Fi Credentials Template
 * 
 * Instructions:
 * 1. Copy this file to "secrets.h" in the same directory:
 *    cp secrets.example.h secrets.h
 * 2. Fill in your Wi-Fi SSID, password, ThingSpeak Channel ID, and Write API Key.
 * 3. Never commit "secrets.h" to git (it is listed in .gitignore).
 */

#ifndef SECRETS_H
#define SECRETS_H

// Wi-Fi Access Point Credentials
#define WIFI_SSID       "YOUR_WIFI_SSID"
#define WIFI_PASSWORD   "YOUR_WIFI_PASSWORD"

// ThingSpeak Cloud Backup Configuration (15.5s minimum upload cadence)
#define TS_CHANNEL_ID   3591448
#define TS_WRITE_KEY    "YOUR_THINGSPEAK_WRITE_API_KEY"

// Direct 1-Second Localhost Stream Ingestion URL (same Wi-Fi LAN)
// Replace with your PC's local Wi-Fi IPv4 shown by scripts/start_dashboard.py
// Leave empty ("") to disable direct local streaming and use ThingSpeak only.
#define LOCAL_INGEST_URL "http://10.112.83.200:8000/api/live/ingest"

#endif // SECRETS_H

