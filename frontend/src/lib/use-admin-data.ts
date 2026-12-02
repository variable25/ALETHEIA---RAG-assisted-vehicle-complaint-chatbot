"use client";

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { ApiRequestError } from "./api";

/** Loads admin data; a 401 sends the user to /login (FR-ADM-01). `error` is true for any other failure. */
export function useAdminData<T>(fetcher: () => Promise<T>, deps: unknown[] = []) {
  const router = useRouter();
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState(false);

  // eslint-disable-next-line react-hooks/exhaustive-deps
  const reload = useCallback(async () => {
    try {
      setData(await fetcher());
      setError(false);
    } catch (e) {
      if (e instanceof ApiRequestError && e.status === 401) router.push("/login");
      else setError(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [router, ...deps]);

  useEffect(() => {
    reload();
  }, [reload]);

  return { data, error, reload };
}
