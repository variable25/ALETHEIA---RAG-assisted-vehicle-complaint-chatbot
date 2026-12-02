"use client";

import { useCallback, useEffect, useState } from "react";
import { Pill } from "@/components/ui";
import { activateConfig, ApiRequestError, listConfigs } from "@/lib/api";
import { useI18n } from "@/lib/i18n";
import type { PipelineConfig } from "@/lib/types";

export default function ConfigsPage() {
  const { t } = useI18n();
  const [configs, setConfigs] = useState<PipelineConfig[] | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(() => {
    listConfigs()
      .then(setConfigs)
      .catch(() => setConfigs([]));
  }, []);
  useEffect(load, [load]);

  async function activate(id: string) {
    setMessage(null);
    try {
      await activateConfig(id);
      load();
    } catch (error) {
      setMessage(error instanceof ApiRequestError && error.status === 409 ? t("configs.embeddingsIncomplete") : t("error.generic.text"));
    }
  }

  return (
    <div className="space-y-4">
      <header>
        <h1 className="font-serif text-[34px] leading-10">{t("configs.title")}</h1>
        <p className="text-slate">{t("configs.subtitle")}</p>
      </header>
      {message && (
        <div role="alert" className="rounded-xl bg-ochre-tint px-3 py-2 text-[13px] text-ochre">
          {message}
        </div>
      )}
      {configs === null ? (
        <p className="text-slate">{t("common.loading")}</p>
      ) : (
        <ul className="grid gap-3 md:grid-cols-2">
          {configs.map((config) => (
            <li key={config.id} className="tile space-y-2">
              <div className="flex items-center justify-between">
                <h2 className="text-[15px] font-semibold">
                  {config.name} <span className="font-mono text-[12px] text-muted">v{config.version}</span>
                </h2>
                {config.is_active ? (
                  <Pill tone="sage">{t("configs.active")}</Pill>
                ) : (
                  <button type="button" className="btn-outline" onClick={() => activate(config.id)}>
                    {t("configs.activate")}
                  </button>
                )}
              </div>
              {config.settings && (
                <dl className="grid grid-cols-[150px_1fr] gap-x-3 gap-y-1 text-[12px]">
                  {Object.entries(config.settings).map(([key, value]) => (
                    <div key={key} className="contents">
                      <dt className="text-slate">{key}</dt>
                      <dd className="font-mono">{typeof value === "object" ? JSON.stringify(value) : String(value)}</dd>
                    </div>
                  ))}
                </dl>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
