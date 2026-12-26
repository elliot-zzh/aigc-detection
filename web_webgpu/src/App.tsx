import { useEffect, useMemo, useRef, useState } from "react";
import { DetectorApp } from "@shared/DetectorApp";
import {
  getMessages,
  loadStoredLocale,
  saveLocale,
  type Locale,
} from "./i18n";
import { createWebGPUAdapter } from "./webgpuAdapter";

export function App() {
  const [locale, setLocale] = useState<Locale>(() => loadStoredLocale());
  const localeRef = useRef<Locale>(locale);
  localeRef.current = locale;

  const adapter = useMemo(() => createWebGPUAdapter(() => localeRef.current), []);
  const messages = getMessages(locale);

  useEffect(() => {
    saveLocale(locale);
    document.documentElement.lang = locale === "zh" ? "zh-CN" : "en";
    document.title = messages.pageTitle;
  }, [locale, messages.pageTitle]);

  return (
    <DetectorApp
      adapter={adapter}
      messages={messages}
      locale={locale}
      onLocaleChange={setLocale}
    />
  );
}
