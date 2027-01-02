import { AuthImage } from "./AuthImage";
import { formatDate } from "./formatDate";
import { normalizeFileType } from "./normalizeFileType";

import type { SearchResultListItem, SearchResultsRecord } from "../types";

export function recordToListItem(
  record: SearchResultsRecord,
  index: number,
  onClick?: () => void
): SearchResultListItem {
  const cover = record.thumbnail ?? record.cover ?? record.metadata?.thumbnail_link;
  const summary = record.summary ?? record.content;
  const fileType = normalizeFileType(record.metadata?.file_extension ?? record.type);

  const sourceName = record.source?.name;
  const categoryText = record.category ?? record.categories?.join(" / ") ?? "Categories";
  const breadcrumbs = [sourceName, categoryText].filter(Boolean) as string[];

  const author = record.owner?.title ?? record.owner?.username ?? record.owner?.name ?? record.last_updated_by?.user?.username;
  const date = formatDate(record.last_updated_by?.timestamp ?? record.metadata?.last_reviewed);

  const typeIconUrl = record.metadata?.icon_link ?? record.icon;
  const typeIcon = typeIconUrl ? (
    <AuthImage src={typeIconUrl} alt="" className="h-5 w-5 rounded-sm object-contain" />
  ) : undefined;

  const codeMeta: string[] = [];
  const isCodeRecord = record.metadata?.content_category === "code" || fileType === "code";
  if (isCodeRecord) {
    const language = record.metadata?.language ?? record.lang;
    if (typeof language === "string" && language) codeMeta.push(language);
    const symbol = (record as { symbol?: unknown }).symbol;
    if (typeof symbol === "string" && symbol) codeMeta.push(symbol);
    const startLine = (record as { start_line?: unknown }).start_line;
    const endLine = (record as { end_line?: unknown }).end_line;
    if (startLine != null || endLine != null) {
      codeMeta.push(`L${startLine ?? "?"}-L${endLine ?? "?"}`);
    }
  }

  return {
    type: "result",
    id: `${record.source?.id ?? record.url ?? record.title}-${index}`,
    title: record.title,
    href: record.url,
    summary,
    cover,
    fileType,
    typeIcon,
    breadcrumbs: breadcrumbs.length ? breadcrumbs : undefined,
    meta: codeMeta.length ? codeMeta : undefined,
    author,
    date,
    onClick,
    isActive: !!record.isActive
  };
}
